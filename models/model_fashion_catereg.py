
from functools import partial
from models.vit import VisionTransformer
from models.xbert import BertConfig, BertModel, BertOnlyMLMHead
from models.resnet import resnet50


import torch
from torch import nn
from torch.nn import functional as F


class FashionSAP(nn.Module):
    def __init__(self,                 
                 config = None,
                 args = None   
                 ):
        super().__init__()

        self.config = config
        self.args = args

        self.visual_encoder = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12, 
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))    
        # self.visual_encoder = resnet50(pretrained=False)
        self.bert_config = BertConfig.from_json_file(config['bert_config'])
        self.text_encoder = BertModel(config=self.bert_config, add_pooling_layer=False)

        text_width = self.text_encoder.config.hidden_size
        embed_dim = config['embed_dim']
        self.vision_proj = nn.Linear(text_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)
        self.fusion_proj = nn.Linear(self.bert_config.hidden_size, embed_dim)

        self.combine_vision_proj = nn.Linear(embed_dim, embed_dim)
        self.combine_text_proj = nn.Linear(embed_dim, embed_dim)
        self.combine_fusion_proj = nn.Linear(embed_dim, embed_dim)

        self.temp = nn.Parameter(torch.ones([]) * config['temp'])

        self.catemap_layer = nn.Sequential(
            nn.Linear(self.bert_config.hidden_size, self.bert_config.hidden_size),
            nn.LayerNorm(self.bert_config.hidden_size,eps=self.bert_config.layer_norm_eps),
            nn.Linear(self.bert_config.hidden_size, args.class_num)

        )
        # self.catemap_layer = nn.Sequential(
        #     nn.Linear(self.bert_config.hidden_size, self.bert_config.hidden_size),
        #     nn.LayerNorm(self.bert_config.hidden_size,eps=self.bert_config.layer_norm_eps),
        #     nn.Linear(self.bert_config.hidden_size, args.class_num)
        # )
        # self.decoder_layer = BertOnlyMLMHead(config=self.bert_config)

    def forward(self, image, text_input_ids, text_attention_mask, outpos,
                attribute_prompt_ids=None, attribute_prompt_masks=None):
        image_embeds = self.visual_encoder(image)
        image_atts = torch.ones(image_embeds.size()[:-1],dtype=torch.long).to(image.device)
        text_output = self.text_encoder(text_input_ids, attention_mask = text_attention_mask,
                                        return_dict = True, mode = 'text')
        text_embeds = text_output.last_hidden_state

        output_pos = self.text_encoder(encoder_embeds = text_embeds,
                                        attention_mask = text_attention_mask,
                                        encoder_hidden_states = image_embeds,
                                        encoder_attention_mask = image_atts,
                                        return_dict = True,
                                        mode = 'fusion',
                                       )
        out_state = output_pos.last_hidden_state
        bs,ss,hs = out_state.size()
        out_cate_pos = outpos.unsqueeze(-1).expand(bs,1,hs)
        cate_state = torch.gather(input=out_state,dim=1,index=out_cate_pos).squeeze()
        if attribute_prompt_ids is not None:
            cate_feats = self.combine_fusion_proj(self.fusion_proj(cate_state))
            attribute_output = self.text_encoder(attribute_prompt_ids, attention_mask=attribute_prompt_masks,
                                                 return_dict = True, mode = 'text')
            attribute_embeds = attribute_output.last_hidden_state
            attribute_feats = F.normalize(self.combine_text_proj(self.text_proj(attribute_embeds[:, 0, :])), dim=1)
            cate_feats = F.normalize(cate_feats, dim=1)
            cate_logit = cate_feats @ attribute_feats.t() / self.temp
        else:
            # cate_logit = self.catemap_layer(cate_feats)
            cate_logit = self.catemap_layer(cate_state)

        return cate_logit


