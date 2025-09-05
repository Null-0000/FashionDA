import argparse
import os
import ruamel.yaml as yaml
import numpy as np
import random
import time
import datetime
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.cuda import amp
from sklearn.metrics import f1_score, precision_recall_fscore_support


from models.model_fashion_catereg import FashionSAP
from models.vit import interpolate_pos_embed
from transformers.models.bert.tokenization_bert import BertTokenizer



import utils
from dataset import create_dataset, create_sampler, create_loader
from scheduler import create_scheduler
from optim import create_optimizer


def train(model, data_loader, optimizer, tokenizer, epoch, warmup_steps, device, scheduler, config, args, scaler,
          model_without_ddp, val_loader, best):
    # train
    model.train()  
    
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('ce_loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    
    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 50
    step_size = 100
    if args.gradient_accumulate:
        step_size = step_size * args.iters_to_accumulate
    warmup_iterations = warmup_steps*step_size  
    lossfunc = nn.CrossEntropyLoss()

    logits = []
    labels = []
    for i, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        batch = [i.to(device, non_blocking=True) for i in batch]
        (image, text_input_ids, text_attention_mask, outpos, label) = batch
        attribute_prompt_ids, attribute_prompt_masks = None, None
        if args.attribute_prompt:
            attribute_prompt_ids = data_loader.dataset.prompt_ids.to(device, non_blocking=True)
            attribute_prompt_masks = data_loader.dataset.prompt_masks.to(device, non_blocking=True)
        with amp.autocast(enabled=args.fp16):
            cate_logit = model(image, text_input_ids, text_attention_mask, outpos,
                               attribute_prompt_ids, attribute_prompt_masks)
            label = label.squeeze()
            loss = lossfunc(input=cate_logit, target=label)

            logits.append(cate_logit.data.cpu().numpy())
            labels.append(label.data.cpu().numpy())

        if args.gradient_accumulate:
            loss = loss / args.iters_to_accumulate
        scaler.scale(loss).backward()
        if not args.gradient_accumulate or (i + 1) % args.iters_to_accumulate == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        # loss.backward()
        # optimizer.step()


        metric_logger.update(ce_loss=loss.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        if epoch==0 and i%step_size==0 and i<=warmup_iterations:
            scheduler.step(i//step_size)

        if i in args.evaluate_time and utils.is_main_process():
            val_logits, val_labels = evaluation(model_without_ddp, val_loader, tokenizer, device, config, args)
            val_result = acc_eval(val_logits, val_labels, args)
            print(val_result)

            log_stats = {**{f'val_{k}': v for k, v in val_result.items()},
                         'epoch': epoch,
                         }
            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps(log_stats) + "\n")

                # if val_result['acc']>best and not args.no_save:
            if val_result['macro_f'] > best and not args.no_save:
                save_obj = {
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(),
                    'config': config,
                    'epoch': epoch,
                    'i': i,
                    'val_result': val_result
                }
                # outpath = os.path.join(args.output_dir,'epcoh'+str(epoch))
                outpath = os.path.join(args.output_dir, 'best')
                if not os.path.exists(outpath):
                    os.makedirs(outpath)
                torch.save(save_obj, os.path.join(outpath, 'checkpoint_best.pth'))
                best = val_result['macro_f']
            model.train()
        if args.distributed:
            dist.barrier()

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())     
    logits = np.concatenate(logits, axis=0)
    labels = np.concatenate(labels, axis=0)
    train_metric = acc_eval(logits, labels)
    print("train metric:", train_metric)
    return {k: "{:.3f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}, best



@torch.no_grad()
def evaluation(model, data_loader, tokenizer, device, config, args):
    # test
    model.eval() 
    
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Evaluation:'    
    
    print('Computing features for evaluation...')
    start_time = time.time()  
    logits = []
    labels = []
    for i, batch in enumerate(metric_logger.log_every(data_loader, 50, header)):
        batch = [i.to(device) for i in batch]
        img, input_ids, attention_mask, outpos, label = batch
        attribute_prompt_ids, attribute_prompt_masks = None, None
        if args.attribute_prompt:
            attribute_prompt_ids = data_loader.dataset.prompt_ids.to(device)
            attribute_prompt_masks = data_loader.dataset.prompt_masks.to(device)
        cate_logit = model(img, input_ids, attention_mask, outpos,
                           attribute_prompt_ids, attribute_prompt_masks)
        label = label.squeeze()
        logits.append(cate_logit)
        labels.append(label)
   
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Evaluation time {}'.format(total_time_str))

    logits = torch.cat(logits, dim=0)
    labels = torch.cat(labels, dim=0)

    return logits.cpu().numpy(), labels.cpu().numpy()

@torch.no_grad()
def acc_eval(logits, labels, args=None):
    acc = 0
    micro_f = 0
    macro_f = 0
    pred = np.argmax(logits, axis=-1)
    acc = np.equal(pred, labels).astype(np.float64).mean()
    micro_f = f1_score(y_true=labels, y_pred=pred, average='micro')
    macro_f = f1_score(y_true=labels, y_pred=pred, average='macro')
    uni_labels = np.unique(np.concatenate([labels, pred], axis=-1))
    _, _, class_f, class_n = precision_recall_fscore_support(y_true=labels, y_pred=pred, average=None,
                                                             labels=uni_labels)
    lowest_idx = class_f.argsort()[:8]
    eval_result =  {'acc':acc,
                    'macro_f':macro_f,
                    'micro_f':micro_f,
                    'lowest_l': uni_labels[lowest_idx].tolist(),
                    'lowest_f': class_f[lowest_idx].tolist(),
                    'lowest_n': class_n[lowest_idx].tolist()}

    return eval_result

def main(args, config):
    if args.cate_kind == 'cate':
        args.class_num = 48
    else:
        args.class_num = 121

    if args.distributed:
        utils.init_distributed_mode(args)
    
    device = torch.device(args.device)

    # fix the seed for reproducibility
    if args.distributed:
        seed = args.seed + utils.get_rank()
    else:
        seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    #### Dataset #### 
    print("Creating dataset")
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
    ]
    tokenizer.add_tokens(inner_slots, special_tokens=True)
    #### tokenizer done ####
    train_dataset, test_dataset = create_dataset('catereg', config, args,tokenizer)  


    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        samplers = create_sampler([train_dataset], [True], num_tasks, global_rank) + [None]
    else:
        samplers = [None, None, None]
    
    # train_loader, val_loader = create_loader([train_dataset, test_dataset],[None, None, None],
    train_loader, val_loader = create_loader([train_dataset, test_dataset],samplers,
                                                          batch_size=[config['batch_size_train']]+[config['batch_size_test']]*2,
                                                          num_workers=[8,8],
                                                          is_trains=[True, False], 
                                                          collate_fns=[None,None])   
       

    #### Model #### 
    print("Creating model")
    model = FashionSAP(config=config, args=args)


    if args.pre_point:
        checkpoint = torch.load(args.pre_point, map_location='cpu')    
        state_dict = checkpoint['model']
        # reshape positional embedding to accomodate for image resolution change if needed
        pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder.pos_embed'],model.visual_encoder)         
        state_dict['visual_encoder.pos_embed'] = pos_embed_reshaped
        if args.temp is not None:
            state_dict['temp'].fill_(args.temp)
        msg = model.load_state_dict(state_dict,strict=False)
        
        print('load checkpoint from %s'%args.pre_point)
        print(msg)
    elif args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        model_state_dict = checkpoint['model']

        msg = model.load_state_dict(model_state_dict,strict=True)  
        print('load checkpoint from %s'%args.checkpoint)
        print(msg)

        
    
    model = model.to(device)   
    
    model_without_ddp = model
    if args.device != 'cpu' and args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    
    arg_opt = utils.AttrDict(config['optimizer'])
    optimizer = create_optimizer(arg_opt, model)
    arg_sche = utils.AttrDict(config['schedular'])
    lr_scheduler, _ = create_scheduler(arg_sche, optimizer)

    scaler = amp.GradScaler(enabled=args.fp16)
    
    max_epoch = config['schedular']['epochs']
    warmup_steps = config['schedular']['warmup_epochs']
    best = 0
    start_epoch = 0
    # best_epoch = 0
    if args.resume:
        # import ipdb; ipdb.set_trace()
        optimizer.load_state_dict(checkpoint['optimizer'])
        # lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint['epoch'] + 1
        best = checkpoint['val_result']['macro_f']
        print(best)

    print("Start training")
    print(args)
    print(config)
    start_time = time.time()    
    for epoch in range(start_epoch, max_epoch):
        if epoch >= (10 if not args.resume else start_epoch + 1):
            break
        if not args.evaluate:
            if args.distributed:
                train_loader.sampler.set_epoch(epoch)
            train_stats, best = train(model, train_loader, optimizer, tokenizer, epoch, warmup_steps, device, lr_scheduler,
                                config, args, scaler, model_without_ddp, val_loader, best)
        logits, labels = evaluation(model_without_ddp, val_loader, tokenizer, device, config, args)

    
        if utils.is_main_process():   
            val_result = acc_eval(logits, labels, args)
            print(val_result)

            
            if args.evaluate:                
                log_stats = {**{f'val_{k}': v for k, v in val_result.items()},                 
                             'epoch': epoch,
                            }
                with open(os.path.join(args.output_dir, "log.txt"),"a") as f:
                    f.write(json.dumps(log_stats) + "\n")     
            else:
                log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                             **{f'val_{k}': v for k, v in val_result.items()},                 
                             'epoch': epoch,
                            }
                with open(os.path.join(args.output_dir, "log.txt"),"a") as f:
                    f.write(json.dumps(log_stats) + "\n")   
                    
                # if val_result['acc']>best and not args.no_save:
                if val_result['macro_f']>best and not args.no_save:
                    save_obj = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'scaler': scaler.state_dict(),
                        'config': config,
                        'epoch': epoch,
                        'val_result': val_result
                    }
                    # outpath = os.path.join(args.output_dir,'epcoh'+str(epoch))
                    outpath = os.path.join(args.output_dir,'best')
                    if not os.path.exists(outpath):
                        os.makedirs(outpath)
                    torch.save(save_obj, os.path.join(outpath, 'checkpoint_best.pth'))  
                    best = val_result['macro_f']
                    # best_epoch = epoch
                    
        if args.evaluate: 
            break
           
        lr_scheduler.step(epoch+warmup_steps+1)
        # lr_scheduler.step(epoch)
        if args.distributed:
            dist.barrier()
        torch.cuda.empty_cache()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str)) 

    # if utils.is_main_process():
    #     with open(os.path.join(args.output_dir, "log.txt"),"a") as f:
    #         f.write("best epoch: %d"%best_epoch)

            
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/fashion_catereg.yaml')
    parser.add_argument('--output_dir', default=None)
    # parser.add_argument('--pre_point', default='checkpoint_best.pth')
    parser.add_argument('--checkpoint', default=None)
    # parser.add_argument('--pre_point', default='outputs/pretrain/epcoh29/checkpoint_best.pth')
    parser.add_argument('--pre_point', default=None)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--resume', action='store_true')
    # parser.add_argument('--evaluate_time', nargs='+', type=int, default=[250, 500, 750, 1000, 1250, 1500, 1750])
    parser.add_argument('--evaluate_time', nargs='+', type=int, default=[500, 1000, 1500])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=66, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', default=False, type=bool)
    parser.add_argument('--fp16', default=True, type=bool)

    parser.add_argument('--max_word_num', default=75, type=int)
    parser.add_argument('--data_root', default='', type=str)
    parser.add_argument('--cate_kind', default='cate', type=str, choices=['cate', 'subcate'])
    parser.add_argument('--prompt', default=False, type=bool)
    parser.add_argument('--attribute_prompt', default=False, type=bool)
    parser.add_argument('--temp', default=None, type=float)
    parser.add_argument('--dropout', default=0.0, type=float)
    parser.add_argument('--product_list_filename', default='productid_list.json', type=str)
    parser.add_argument('--gradient_accumulate', action='store_true')
    parser.add_argument('--iters_to_accumulate', type=int, default=1)
    parser.add_argument('--no_save', action='store_true')
    parser.add_argument('--lr', default=None, type=float)
    # parser.add_argument('--warmup_lr', default=None, type=float)
    # parser.add_argument('--warmup_epochs', default=None, type=int)
    args = parser.parse_args()

    # assert not args.distributed, "fp16 incompatible with ddp"
    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    if args.lr is not None:
        config['optimizer']['lr'] = config['schedular']['lr'] = args.lr
    # if args.warmup_epochs is not None:
    #     config['schedular']['warmup_epochs'] = args.warmup_epochs
    # if args.warmup_lr is not None:
    #     config['schedular']['warmup_lr'] = args.warmup_lr

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args, config)
