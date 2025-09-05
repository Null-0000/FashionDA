from functools import partial
from models.vit import VisionTransformer
from models.resnet import resnet50

from models.xbert import BertConfig, BertModel, BertOnlyMLMHead, ACT2FN

import torch
from torch import nn
import torch.nn.functional as F

from utils import is_dist_avail_and_initialized


class Replace_Predictor(nn.Module):
    def __init__(self, config, args):
        super().__init__()
        self.dense_layer = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.act_fun = ACT2FN[config.hidden_act]
        self.norm_layer = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.predict_layer = nn.Linear(config.hidden_size, args.replace_kind_num)

    def forward(self, hidden_embedding):
        hidden_feat = self.dense_layer(hidden_embedding)
        hidden_feat = self.act_fun(hidden_feat)
        hidden_feat = self.norm_layer(hidden_feat)
        hidden_feat = self.predict_layer(hidden_feat)

        return hidden_feat


class FashionSAP(nn.Module):
    def __init__(self,
                 config=None,
                 args=None
                 ):
        super().__init__()

        self.config = config
        self.args = args
        embed_dim = config['embed_dim']
        vision_width = config['vision_width']
        self.visual_encoder = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))

        # self.visual_encoder = resnet50(pretrained=False)  #framework for ablation study

        self.bert_config = BertConfig.from_json_file(config['bert_config'])
        self.text_encoder = BertModel(config=self.bert_config, add_pooling_layer=False)
        text_width = self.text_encoder.config.hidden_size
        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)
        self.fusion_proj = nn.Linear(self.bert_config.hidden_size, embed_dim)

        self.combine_vision_proj = nn.Linear(embed_dim, embed_dim)
        self.combine_text_proj = nn.Linear(embed_dim, embed_dim)
        self.combine_fusion_proj = nn.Linear(embed_dim, embed_dim)



        self.temp = nn.Parameter(torch.ones([]) * config['temp'])
        self.queue_size = config['queue_size']
        self.momentum = config['momentum']
        self.itm_head = nn.Linear(text_width, 2)

        # create momentum models
        self.visual_encoder_m = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        # self.visual_encoder_m = resnet50(pretrained=False)
        self.vision_proj_m = nn.Linear(vision_width, embed_dim)
        self.text_encoder_m = BertModel(config=self.bert_config, add_pooling_layer=False)
        self.text_proj_m = nn.Linear(text_width, embed_dim)
        self.combine_vision_proj_m = nn.Linear(embed_dim, embed_dim)
        self.combine_text_proj_m = nn.Linear(embed_dim, embed_dim)


        ##### creat decode and replace layer
        self.decoder_layer = BertOnlyMLMHead(config=self.bert_config)
        self.replace_predict_layer = Replace_Predictor(config=self.bert_config, args=args)

        self.model_pairs = [[self.visual_encoder, self.visual_encoder_m],
                            [self.vision_proj, self.vision_proj_m],
                            [self.text_encoder, self.text_encoder_m],
                            [self.text_proj, self.text_proj_m],
                            [self.combine_text_proj, self.combine_text_proj_m],
                            [self.combine_vision_proj, self.combine_vision_proj_m]
                            ]
        self.copy_params()

        # create the queue for better compative
        self.register_buffer("image_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("text_queue", torch.randn(embed_dim, self.queue_size))  # 存总体的文本表征
        self.register_buffer("caption_queue", torch.randn(embed_dim, self.queue_size))  # 存纯caption的文本表征
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("image_queue_ptr", torch.zeros(1, dtype=torch.long))

        self.register_buffer("text_idx_queue", torch.full((1, self.queue_size), -100))  # product_id
        self.register_buffer("image_idx_queue", torch.full((1, self.queue_size), -100))
        self.register_buffer("image_capidx_queue", torch.full((1, self.queue_size), -100))

        self.image_queue = F.normalize(self.image_queue, dim=0)
        self.text_queue = F.normalize(self.text_queue, dim=0)
        self.caption_queue = F.normalize(self.caption_queue, dim=0)

    def get_fine_grained_input(self, text_input_ids, text_attention_mask, input_labels):
        bs = text_input_ids.shape[0]
        attr_masks = text_input_ids.new_zeros((bs, 6))
        for i in range(6):
            attr_masks[:, i] = (input_labels == i).any(-1)

        input_ids = torch.cat([text_input_ids[:, [0]].repeat(1, 6), text_input_ids], dim=1)  # 新增六个CLS用于attribute表征
        cls_labels = torch.arange(6).expand(bs, -1).to(input_labels.device)  # 六个CLS的label分别为0到5
        input_labels = torch.cat([cls_labels, input_labels], dim=1)
        text_attention_mask = torch.cat([text_attention_mask.new_ones(bs, 6), text_attention_mask], dim=1)

        # 分开caption及各个attribute的mask
        extended_attention_mask = (input_labels[:, None] == input_labels[:, :, None]).long()
        extended_attention_mask = extended_attention_mask * text_attention_mask[:, None]
        return input_ids, extended_attention_mask, attr_masks

    def forward(self, image, text_input_ids, text_attention_mask, alpha, beta, temp_p, cap_idx, image_idx, image2_idx,
                mask_labels=None, replace_labels=None, image2=None, input_labels=None, attr_map=None):
        with torch.no_grad():
            self.temp.clamp_(0.001, 0.5)
        bs = image.shape[0]

        image_embeds = self.visual_encoder(image)
        image_atts = torch.ones(image_embeds.size()[:-1],dtype=torch.long).to(image.device)

        image_feat = F.normalize(self.combine_vision_proj(self.vision_proj(image_embeds[:,0,:])),dim=-1)
        text_output = self.text_encoder(text_input_ids, attention_mask = text_attention_mask,
                                        return_dict=True, mode='text')
        text_embeds = text_output.last_hidden_state

        text_feat = F.normalize(self.combine_text_proj(self.text_proj(text_embeds[:, 0, :])), dim=-1)
        sign_feat = F.normalize(self.combine_text_proj(self.text_proj(text_embeds[:, 1, :])), dim=-1)

        fg_text_input_ids, fg_attention_mask, attr_mask = self.get_fine_grained_input(
            text_input_ids, text_attention_mask, input_labels)
        fg_text_output = self.text_encoder(fg_text_input_ids, attention_mask=fg_attention_mask, return_dict=True,
                                           mode='text')
        fg_text_embeds = fg_text_output.last_hidden_state
        cap_feat = F.normalize(self.combine_text_proj(self.text_proj(fg_text_embeds[:, 6, :])), dim=-1)
        attr_feat = F.normalize(self.combine_text_proj(self.text_proj(fg_text_embeds[:, :6, :])), dim=-1)

        ####cal cantrastive loss
        with torch.no_grad():
            self._momentum_update()
            image1_embeds_m = self.visual_encoder_m(image)
            image2_embeds_m = self.visual_encoder_m(image2)

            image_feat_m = F.normalize(self.combine_vision_proj_m(self.vision_proj_m(image1_embeds_m[:, 0, :])), dim=-1)
            image2_feat_m = F.normalize(self.combine_vision_proj_m(self.vision_proj_m(image2_embeds_m[:, 0, :])),
                                        dim=-1)

            # image_feat_all = torch.cat([image_feat_m.t(),self.image_queue.clone().detach()],dim=1)
            mv_image_feat_m = torch.cat([image_feat_m, image2_feat_m], dim=0)
            mv_image_idx = torch.cat([image_idx, image2_idx], dim=0)

            image_feat_all = torch.cat([mv_image_feat_m.t(), self.image_queue.clone().detach()], dim=1)

            text_output_m = self.text_encoder_m(text_input_ids, attention_mask=text_attention_mask,
                                                return_dict=True, mode='text')
            text_feat_m = F.normalize(self.combine_text_proj_m(self.text_proj_m(text_output_m.last_hidden_state[:,0,:])), dim=-1)
            text_feat_all = torch.cat([text_feat_m.t(), self.text_queue.clone().detach()], dim=1)

            fg_text_output_m = self.text_encoder_m(fg_text_input_ids, attention_mask=fg_attention_mask,
                                                   return_dict=True, mode='text')
            fg_text_embeds_m = fg_text_output_m.last_hidden_state
            cap_feat_m = F.normalize(self.combine_text_proj_m(self.text_proj_m(fg_text_embeds_m[:, 6, :])), dim=-1)
            # attr_feat_m = F.normalize(self.combine_text_proj_m(self.text_proj_m(fg_text_embeds[:, :6, :])), dim=-1)
            attr_feat_m = F.normalize(self.combine_text_proj_m(self.text_proj_m(fg_text_embeds_m[:, :6, :])), dim=-1)

            cap_feat_all = torch.cat([cap_feat_m.t(), self.caption_queue.clone().detach()], dim=1)

            sim_i2t_m = image_feat_m @ text_feat_all / self.temp
            sim_t2i_m = text_feat_m @ image_feat_all / self.temp

            cap_idx = cap_idx.view(-1, 1)
            cap_idx_all = torch.cat([cap_idx.t(), self.text_idx_queue.clone().detach()], dim=1)
            pos_idx = torch.eq(cap_idx, cap_idx_all).float()
            sim_targets = pos_idx / pos_idx.sum(1, keepdim=True)  # 每个example对应多个正例，取平均

            image_capidx_all = torch.cat([cap_idx.t(), cap_idx.t(), self.image_capidx_queue.clone().detach()], dim=1)
            pos_idx2 = torch.eq(cap_idx, image_capidx_all).float()
            # sim_t2i_pos_m = sim_t2i_m * pos_idx2 + (-100000) * (1 - pos_idx2)
            # sim_2i_targets_m = beta * F.softmax(sim_t2i_pos_m, dim=1) + (1 - beta) * (pos_idx2 / pos_idx2.sum(1, keepdim=True))

            sim_i2t_targets = alpha * F.softmax(sim_i2t_m, dim=1) + (1 - alpha) * sim_targets
            # sim_t2i_targets = alpha * F.softmax(sim_t2i_m, dim=1) + (1 - alpha) * sim_2i_targets_m

            # image-caption的MoD
            sim_i2c_m = image_feat_m @ cap_feat_all / self.temp
            sim_c2i_m = cap_feat_m @ image_feat_all / self.temp

            # sim_c2i_pos_m = sim_c2i_m * pos_idx2 + (-100000) * (1 - pos_idx2)
            # sim_c2i_targets_m = beta * F.softmax(sim_c2i_pos_m, dim=1) + (1 - beta) * (pos_idx2 / pos_idx2.sum(1, keepdim=True))
            sim_i2c_targets = alpha * F.softmax(sim_i2c_m, dim=1) + (1 - alpha) * sim_targets
            # sim_c2i_targets = alpha * F.softmax(sim_c2i_m, dim=1) + (1 - alpha) * sim_c2i_targets_m


        sim_i2t = image_feat @ text_feat_all
        sim_t2i = text_feat @ image_feat_all

        sim_t2i_pos = sim_t2i * pos_idx2 + (-100000) * (1 - pos_idx2)
        sim_t2i_targets = alpha * F.softmax(sim_t2i_m, dim=1) + \
                          (1 - alpha) * F.softmax(sim_t2i_pos / temp_p, dim=1).detach()

        sim_i2t = sim_i2t / self.temp
        sim_t2i = sim_t2i / self.temp
        loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1) * sim_i2t_targets, dim=1).mean()
        loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1) * sim_t2i_targets, dim=1).mean()

        loss_ita = (loss_i2t + loss_t2i) / 2

        self._dequeue_and_enqueue(mv_image_feat_m, text_feat_m, image_idx=mv_image_idx, cap_idx=cap_idx, cap_feat=cap_feat_m)
        #######cal token sim loss
        symbol_feature = F.normalize(sign_feat, dim=-1)
        symbol_simloss = symbol_feature.mul(image_feat).sum(dim=-1).add(1).div(2).mul(-1).add(1).mean()

        ###=================================###
        # forward the positve image-text pair
        cap_labels = input_labels == 6
        text_attention_mask_fusion = cap_labels[:, None] == cap_labels[:, :, None]
        text_attention_mask_fusion = text_attention_mask_fusion * text_attention_mask[:, None]
        output_pos = self.text_encoder(encoder_embeds=text_embeds,
                                        # attention_mask = text_attention_mask,
                                        attention_mask = text_attention_mask_fusion,
                                        encoder_hidden_states = image_embeds,
                                       encoder_attention_mask=image_atts,
                                       return_dict=True,
                                       mode='fusion',
                                       )
        fusion_embeds = output_pos.last_hidden_state
        fusion_feat = F.normalize(self.combine_fusion_proj(self.fusion_proj(fusion_embeds[:, 0, :])), dim=-1)

        ####### cal attribute contrastive loss
        sim_i2a = image_feat @ attr_feat_m.permute(1, 2, 0)  # 6, bs, bs
        sim_a2i = attr_feat_m.permute(1, 0, 2) @ mv_image_feat_m.t()  # 6, bs, 2bs

        sim_i2a_targets = sim_a2i_targets = attr_map / attr_map.sum(2, keepdim=True)
        sim_a2i_mv_targets = (F.softmax(sim_a2i.view(6, bs, 2, bs) / temp_p, dim=2) *
                              sim_a2i_targets[:, :, None]).view(6, bs, 2*bs).detach()

        sim_i2a = sim_i2a / self.temp
        sim_a2i = sim_a2i / self.temp
        loss_i2a = -torch.sum(F.log_softmax(sim_i2a, dim=2) * sim_i2a_targets * attr_mask.t()[:, None], dim=2).mean()
        loss_a2i = -torch.sum(F.log_softmax(sim_a2i, dim=2) * sim_a2i_mv_targets, dim=2)
        loss_a2i = (loss_a2i * attr_mask.t()).sum() / attr_mask.sum()
        loss_iaa = (loss_i2a + loss_a2i) / 2

        sim_f2a = fusion_feat @ attr_feat.permute(1, 2, 0) / self.temp
        loss_f2a = -torch.sum(F.log_softmax(sim_f2a, dim=2) * sim_i2a_targets * attr_mask.t()[:, None], dim=2).mean()
        loss_a2f = -torch.sum(F.log_softmax(sim_f2a.permute(0, 2, 1), dim=2) * sim_a2i_targets, dim=2)
        loss_a2f = (loss_a2f * attr_mask.t()).sum() / attr_mask.sum()
        loss_faa = (loss_f2a + loss_a2f) / 2

        sim_i2c = image_feat @ cap_feat_all
        sim_c2i = cap_feat @ image_feat_all

        sim_c2i_pos = sim_c2i * pos_idx2 + (-100000) * (1 - pos_idx2)
        sim_c2i_targets = alpha * F.softmax(sim_c2i_m, dim=1) + \
                          (1 - alpha) * F.softmax(sim_c2i_pos/temp_p, dim=1).detach()
        sim_i2c = sim_i2c / self.temp
        sim_c2i = sim_c2i / self.temp

        loss_i2c = -torch.sum(F.log_softmax(sim_i2c, dim=1) * sim_i2c_targets, dim=1).mean()
        loss_c2i = -torch.sum(F.log_softmax(sim_c2i, dim=1) * sim_c2i_targets, dim=1).mean()
        loss_ica = (loss_i2c + loss_c2i) / 2

        loss_iaa = (loss_iaa + loss_ica) / 2
        # loss_iaa = 0.8 * loss_iaa + 0.2 * loss_ica

        with torch.no_grad():
            bs = image.size(0)
            weights_i2t = sim_i2t[:, :bs].clone().detach()
            weights_t2i = sim_t2i[:, :bs].clone().detach()
            weights_i2t.fill_diagonal_(-1000)
            weights_t2i.fill_diagonal_(-1000)
            weights_i2t = F.softmax(weights_i2t, dim=1)
            weights_t2i = F.softmax(weights_t2i, dim=1)
            weights_i2t.fill_diagonal_(0)
            weights_t2i.fill_diagonal_(0)


        # select a negative image for each text
        image_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds_neg.append(image_embeds[neg_idx])
        image_embeds_neg = torch.stack(image_embeds_neg, dim=0)

        # select a negative text for each image
        text_embeds_neg = []
        text_atts_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_embeds_neg.append(text_embeds[neg_idx])

            # text_atts_neg.append(text_attention_mask[neg_idx])
            text_atts_neg.append(text_attention_mask_fusion[neg_idx])
        text_embeds_neg = torch.stack(text_embeds_neg, dim=0)
        text_atts_neg = torch.stack(text_atts_neg, dim=0)

        text_embeds_all = torch.cat([text_embeds, text_embeds_neg], dim=0)
        # text_atts_all = torch.cat([text_attention_mask, text_atts_neg],dim=0)
        text_atts_all = torch.cat([text_attention_mask_fusion, text_atts_neg],dim=0)

        image_embeds_all = torch.cat([image_embeds_neg,image_embeds],dim=0)
        image_atts_all = torch.cat([image_atts, image_atts], dim=0)

        output_neg = self.text_encoder(encoder_embeds=text_embeds_all,
                                       attention_mask=text_atts_all,
                                       encoder_hidden_states=image_embeds_all,
                                       encoder_attention_mask=image_atts_all,
                                       return_dict=True,
                                       mode='fusion',
                                       )

        vl_embeddings = torch.cat([output_pos.last_hidden_state[:, 0, :], output_neg.last_hidden_state[:, 0, :]], dim=0)
        vl_output = self.itm_head(vl_embeddings)

        itm_labels = torch.cat([torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)],
                               dim=0).to(image.device)
        loss_itm = F.cross_entropy(vl_output, itm_labels)

        crossentropy_func = nn.CrossEntropyLoss()
        fusion_embeds = output_pos.last_hidden_state
        replace_embedding = fusion_embeds
        mask_logit = self.decoder_layer(fusion_embeds)
        replace_logit = self.replace_predict_layer(replace_embedding)
        mask_loss = crossentropy_func(mask_logit.view(-1, self.bert_config.vocab_size), mask_labels.view(-1))
        replace_loss = crossentropy_func(replace_logit.view(-1, self.args.replace_kind_num), replace_labels.view(-1))


        return loss_ita, loss_iaa, loss_faa, loss_itm, symbol_simloss, mask_loss, replace_loss



    @torch.no_grad()
    def copy_params(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data.copy_(param.data)  # initialize
                param_m.requires_grad = False  # not update by gradient

    @torch.no_grad()
    def _momentum_update(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data = param_m.data * self.momentum + param.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, image_feat, text_feat, fusion_feat=None, image_idx=None, cap_idx=None, cap_feat=None):
        # gather keys before updating queue
        image_feats = concat_all_gather(image_feat)
        text_feats = concat_all_gather(text_feat)
        image_idxs = concat_all_gather(image_idx)
        cap_idxs = concat_all_gather(cap_idx)

        image_batch_size = image_feats.shape[0]
        batch_size = text_feats.shape[0]
        image_ptr = int(self.image_queue_ptr)
        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0 and self.queue_size % image_batch_size == 0  # for simplicity
        # replace the keys at ptr (dequeue and enqueue)
        self.image_queue[:, image_ptr:image_ptr + image_batch_size] = image_feats.T
        self.text_queue[:, ptr:ptr + batch_size] = text_feats.T
        if fusion_feat is not None:
            self.fusion_queue[:, ptr:ptr + batch_size] = fusion_feat.T
        if cap_feat is not None:
            cap_feats = concat_all_gather(cap_feat)
            self.caption_queue[:, ptr:ptr + batch_size] = cap_feats.T

        self.image_idx_queue[:, image_ptr:image_ptr + image_batch_size] = image_idxs.T
        self.image_capidx_queue[:, image_ptr:image_ptr + image_batch_size] = torch.cat([cap_idxs, cap_idxs], dim=0).T
        self.text_idx_queue[:, ptr:ptr + batch_size] = cap_idxs.T
        ptr = (ptr + batch_size) % self.queue_size  # move pointer
        image_ptr = (image_ptr + image_batch_size) % self.queue_size
        self.queue_ptr[0] = ptr
        self.image_queue_ptr[0] = image_ptr


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    if not is_dist_avail_and_initialized():
        return tensor

    tensors_gather = [torch.ones_like(tensor)
                      for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output
