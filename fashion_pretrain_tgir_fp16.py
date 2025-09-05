import argparse
import os
import ruamel.yaml as yaml
import numpy as np
import random
import time
import datetime
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

import torch.backends.cudnn as cudnn
import torch.distributed as dist

from models.model_fashion_pretrain_tgir import FashionSAP
from models.vit import interpolate_pos_embed
from transformers.models.bert.tokenization_bert import BertTokenizer

import utils
from dataset import create_dataset, create_sampler, create_loader
from dataset.fashiongen_dataset import collate_fn
from scheduler import create_scheduler
from optim import create_optimizer
from torch.cuda import amp


def train(model, data_loader, optimizer, epoch, warmup_steps, device, scheduler, config, args, scaler):
    # train
    model.train()  
    
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('ifa', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 50
    step_size = 100
    warmup_iterations = warmup_steps*step_size  

    for i, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # batch = [item.to(device, non_blocking=True) for item in batch]
        batch = {key: item.to(device, non_blocking=True) for key, item in batch.items()}
        # (image, text_input_ids, text_attention_mask, mask_labels, replace_labels, attr_sign, attr_map, idx) = batch
            
        if epoch>0 or not config['warm_up']:
            alpha = config['alpha']
        else:
            alpha = config['alpha']*min(1,i/len(data_loader))

        with amp.autocast(enabled=args.fp16):
            # loss_ita, loss_iaa, loss_itm, symbol_simloss, mask_loss, replace_loss = model(
            #     image, text_input_ids, text_attention_mask,alpha=alpha, idx=idx, mask_labels=mask_labels,
            #     replace_labels=replace_labels, attr_sign=attr_sign, attr_map=attr_map)
            loss_ifa = model(
                image=batch['img'],
                image2=batch['img2'],
                text_input_ids=batch['input_ids'],
                text_attention_mask=batch['attention_mask'],
                alpha=alpha,
                idx=batch['cap_index'],
                mask_labels=batch['mask_labels'],
                replace_labels=batch['replace_labels'],
                attr_sign=batch['attr_sign'],
                attr_map=batch['attributes_map']
            )

            loss = loss_ifa

        scaler.scale(loss).backward()

        if not args.gradient_accumulate or (i + 1) % args.iters_to_accumulate == 0:
            # loss.backward()
            # optimizer.step()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        metric_logger.update(ifa=loss_ifa.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        if epoch==0 and i%step_size==0 and i<=warmup_iterations: 
            scheduler.step(i//step_size)         
        
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())     
    return {k: "{:.3f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluation(model, data_loader, tokenizer, device, config, args):
    # test
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Evaluation:'

    start_time = time.time()

    text_feats = []
    img_feats = []
    text_embeds = []
    img_embeds = []
    text_atts = []
    texts = data_loader.dataset.texts
    text_num = len(texts)
    tbs = 256
    for i in range(0, text_num, tbs):
        text = texts[i:min(text_num, i + tbs)]
        text_input = tokenizer(text, padding='max_length', truncation=True, max_length=args.max_word_num,
                               return_tensors="pt").to(device)
        text_embed = model.text_encoder(text_input.input_ids, attention_mask=text_input.attention_mask,
                                        return_dict=True, mode='text')
        text_embed = text_embed.last_hidden_state
        text_feat = model.combine_text_proj(model.text_proj(text_embed[:, 0, :]))
        text_feats.append(text_feat)

    print('computing imgs feature')

    for i, batch in enumerate(metric_logger.log_every(data_loader, 50, header)):
        img = batch[0].to(device)
        img_embed = model.visual_encoder(img)
        img_feat = model.combine_vision_proj(model.vision_proj(img_embed[:, 0, :]))
        img_feats.append(img_feat)

    text_feats = torch.cat(text_feats, dim=0)
    img_feats = torch.cat(img_feats, dim=0)
    text_feats_normal = F.normalize(text_feats, dim=-1)
    img_feats_normal = F.normalize(img_feats, dim=-1)
    sim_t2i = text_feats_normal @ img_feats_normal.t()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Evaluation time {}'.format(total_time_str))

    return sim_t2i.T.cpu().numpy(), sim_t2i.cpu().numpy()


@torch.no_grad()
def itm_eval(scores_i2t, scores_t2i, img2txt=None, txt2img=None, tiny_i2t=None, tiny_t2i=None):
    if img2txt is None:
        img2txt = {i: i for i in range(scores_i2t.shape[0])}
        txt2img = {k: [v] for k, v in img2txt.items()}

    print('calculating i2t ranks')
    # Images->Text
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == img2txt[index])[0][0]
    # Compute metrics
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    # tiny Images -> Text
    tr1_tiny = 0
    tr5_tiny = 0
    tr10_tiny = 0
    if tiny_i2t is not None:
        img_indexes, txt_indexes = tiny_i2t
        tiny_score_i2t = np.zeros(txt_indexes.shape)
        tiny_score = scores_i2t[img_indexes]
        for i, t_socre in enumerate(tiny_score):
            tiny_score_i2t[i] = t_socre[txt_indexes[i]]
        ranks = np.zeros(tiny_score_i2t.shape[0])
        for index, score in enumerate(tiny_score_i2t):
            inds = np.argsort(score)[::-1]
            ranks[index] = np.where(inds == 100)[0][0]
        # Compute metrics
        tr1_tiny = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
        tr5_tiny = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
        tr10_tiny = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    # Text->Images
    print('calculating t2i ranks')
    ranks = np.zeros(scores_t2i.shape[0])
    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        rank = 100000
        for i in txt2img[index]:
            tmp = np.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank
    # Compute metrics
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    # tiny text -> Images
    ir1_tiny = 0
    ir5_tiny = 0
    ir10_tiny = 0
    if tiny_t2i is not None:
        txt_indexes, img_indexes = tiny_t2i
        tiny_score_t2i = np.zeros(img_indexes.shape)
        tiny_score = scores_t2i[txt_indexes]
        for i, t_socre in enumerate(tiny_score):
            tiny_score_t2i[i] = t_socre[img_indexes[i]]
        ranks = np.zeros(tiny_score_t2i.shape[0])
        for index, score in enumerate(tiny_score_t2i):
            inds = np.argsort(score)[::-1]
            ranks[index] = np.where(inds == 100)[0][0]
        # Compute metrics
        ir1_tiny = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
        ir5_tiny = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
        ir10_tiny = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr1 + ir1) / 2

    eval_result = {'txt_r1': tr1,
                   'txt_r5': tr5,
                   'txt_r10': tr10,
                   'txt_r_mean': tr_mean,
                   'tiny_txt_r1': tr1_tiny,
                   'tiny_txt_r5': tr5_tiny,
                   'tiny_txt_r10': tr10_tiny,
                   'img_r1': ir1,
                   'img_r5': ir5,
                   'img_r10': ir10,
                   'tiny_img_r1': ir1_tiny,
                   'tiny_img_r5': ir5_tiny,
                   'tiny_img_r10': ir10_tiny,
                   'img_r_mean': ir_mean,
                   'r_mean': r_mean}
    return eval_result


def main(args, config):
    # utils.init_distributed_mode(args)
    
    device = torch.device(args.device)

    # fix the seed for reproducibility
    # seed = args.seed + utils.get_rank()
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    
    #### process tokenizer
    tokenizer = BertTokenizer.from_pretrained(config['tokenizer_config'])
    inner_slots = [
            '[tops_sign]',
            '[pants_sign]',
            '[skirts_sign]',
            '[dresses_sign]',
            '[coats_sign]',
            '[shoes_sign]',
            '[bags_sign]',
            '[accessories_sign]',
            '[others_sign]',
            '[prompt_1]'
            '[prompt_2]'
            '[prompt_3]'
            '[prompt_4]'
            '[prompt_5]'
    ]
    tokenizer.add_tokens(inner_slots, special_tokens=True)
    #### tokenizer done ####
    #### Dataset #### 
    print("Creating dataset")
    train_dataset, test_dataset = create_dataset('pretrain', config, args,tokenizer)
    # if args.distributed:
    #     num_tasks = utils.get_world_size()
    #     global_rank = utils.get_rank()
    #     samplers = create_sampler([train_dataset], [True], num_tasks, global_rank) + [None]
    # else:
    #     samplers = [None, None, None]
    
    train_loader, test_loader = create_loader([train_dataset, test_dataset], [None, None, None],
                                                          batch_size=[config['batch_size_train']]+[config['batch_size_test']]*2,
                                                          num_workers=[args.num_workers]*2,
                                                          is_trains=[True, False], 
                                                          collate_fns=[collate_fn,None])
       

    #### Model #### 
    print("Creating model")
    model = FashionSAP(config=config, args=args)

    if args.pre_point:
        checkpoint = torch.load(args.pre_point, map_location='cpu')
        state_dict = checkpoint['model']
        
        # reshape positional embedding to accomodate for image resolution change
        pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder.pos_embed'],model.visual_encoder)         
        state_dict['visual_encoder.pos_embed'] = pos_embed_reshaped
        m_pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder_m.pos_embed'],model.visual_encoder_m)   
        state_dict['visual_encoder_m.pos_embed'] = m_pos_embed_reshaped 
        
        for key in list(state_dict.keys()):
            if 'bert' in key:
                encoder_key = key.replace('bert.','')         
                state_dict[encoder_key] = state_dict[key] 
                del state_dict[key]
        del state_dict['temp']
        del state_dict['image_queue']
        if 'fusion_queue' in state_dict:
            del state_dict['fusion_queue']
        del state_dict['queue_ptr']
        del state_dict['idx_queue']
        msg = model.load_state_dict(state_dict,strict=False)
        
        print('load checkpoint from %s'%args.pre_point)
        print(msg)
    elif args.bert_point and args.vit_point:
        t_checkpoint = torch.load(args.bert_point, map_location='cpu')
        t_checkpoint = utils.text_state_compatibility(t_checkpoint)
        msg = model.text_encoder.load_state_dict(t_checkpoint, strict=False)
        print('load checkpoint from %s'%args.bert_point)
        print(msg)
        
        v_checkpoint = torch.load(args.vit_point, map_location='cpu')['model']
        pos_embed_reshaped = interpolate_pos_embed(v_checkpoint['pos_embed'],model.visual_encoder)         
        v_checkpoint['pos_embed'] = pos_embed_reshaped
        for k in list(v_checkpoint.keys()):
            if k.startswith('head.'):
                del v_checkpoint[k]
        msg = model.visual_encoder.load_state_dict(v_checkpoint, strict=True)
        print('load checkpoint from %s'%args.vit_point)
        print(msg)
    
    model = model.to(device)   
    
    model_without_ddp = model
    # if args.device != 'cpu' and args.distributed:
    #     model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    #     model_without_ddp = model.module
    
    arg_opt = utils.AttrDict(config['optimizer'])
    optimizer = create_optimizer(arg_opt, model)
    arg_sche = utils.AttrDict(config['schedular'])
    lr_scheduler, _ = create_scheduler(arg_sche, optimizer)

    scaler = amp.GradScaler(enabled=args.fp16)

    start_epoch = 0
    max_epoch = config['schedular']['epochs']
    warmup_steps = config['schedular']['warmup_epochs']
    print(args)
    print(config)
    print("Start training")
    start_time = time.time()
    for epoch in range(start_epoch, max_epoch):
        # if args.distributed:
        #     train_loader.sampler.set_epoch(epoch)
        train_stats = train(model, train_loader, optimizer, epoch, warmup_steps, device, lr_scheduler, config, args, scaler)
        print(train_stats)
        # if epoch > int(max_epoch/2):
        save_obj = {
            'model': model_without_ddp.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'config': config,
            'epoch': epoch,
        }
        outpath = os.path.join(args.output_dir,'epcoh'+str(epoch))
        if not os.path.exists(outpath):
            os.makedirs(outpath)
        torch.save(save_obj, os.path.join(outpath, 'checkpoint_best.pth'))

        lr_scheduler.step(epoch+warmup_steps+1)  
        # dist.barrier()
        torch.cuda.empty_cache()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str)) 
              

            
if __name__ == '__main__':
    parser = argparse.ArgumentParser()     
    parser.add_argument('--config', default='./configs/fashion_pretrain.yaml')
    parser.add_argument('--output_dir', default='')
    parser.add_argument('--pre_point', default=None)
    # parser.add_argument('--bert_point', default='bert-base-uncased-pytorch_model.bin')
    # parser.add_argument('--vit_point', default='deit_base_patch16_224-b5f2ef4d.pth')


    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=66, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')    
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', default=False, type=bool)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--gradient_accumulate', action='store_true')
    parser.add_argument('--iters_to_accumulate', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    # parser.add_argument('--sub_dataset', default=False, type=bool)
    parser.add_argument('--all_images', action='store_true')

    parser.add_argument('--max_word_num', default=100, type=int)
    parser.add_argument('--data_root', default='', type=str)
    parser.add_argument('--catemap_filename', default='fashion_annotation/categorys_to_sign.txt', type=str)
    parser.add_argument('--product_list_filename', default='productid_list.json', type=str)
    parser.add_argument('--replace_kind_num', default=2, type=int)
    parser.add_argument('--save_interval', default=1, type=int)
    
    args = parser.parse_args()
    args.use_attr = False
    assert not args.distributed, "fp16 incompatible with ddp"
    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args, config)
