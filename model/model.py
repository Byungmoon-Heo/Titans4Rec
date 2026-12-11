
import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss
from titan_memory import get_memory_module

class Titans4Rec(SequentialRecommender):
    def __init__(self, config, dataset):
        super(Titans4Rec, self).__init__(config, dataset)

        self.hidden_size = config['hidden_size']
        self.n_layers    = config['num_layers']
        self.dropout_prob = config['dropout_prob']
        self.loss_type    = config['loss_type']

        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.pos_embedding  = nn.Embedding(self.max_seq_length, self.hidden_size)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)

        n_persistent       = config['n_persistent']
        n_long_tokens      = config['n_long_tokens']
        window_size        = config['window_size']
        memory_depth       = config['memory_depth']
        n_heads            = config['n_heads']
        mem_dropout        = config['mem_dropout']
        dropout            = config['dropout_prob']
        test_time_update   = config['test_time_update']
        meta_backprop      = config['meta_backprop']
        truncate_windows   = config['truncate_windows']
        conv_kernel_size   = config['conv_kernel_size']
        conv_use_pointwise = config['conv_use_pointwise']
        ttu_chunk_len      = config['ttu_chunk_len']
        mem_read_chunk_len = config['mem_read_chunk_len']
        memory_variant     = config['memory_variant']

        self.blocks = nn.ModuleList([
            get_memory_module(
                d_model=self.hidden_size, depth=memory_depth, variant=memory_variant,
                n_persistent=n_persistent, n_long=n_long_tokens, window_size=window_size,
                dropout=dropout, n_heads=n_heads, mem_dropout=mem_dropout,
                test_time_update=test_time_update, meta_backprop=meta_backprop,
                truncate_windows=truncate_windows, conv_kernel_size=conv_kernel_size,
                conv_use_pointwise=conv_use_pointwise, ttu_chunk_len=ttu_chunk_len,
                mem_read_chunk_len=mem_read_chunk_len
            ) for _ in range(self.n_layers)
        ])

        self.dropout = nn.Dropout(self.dropout_prob)
        self.LayerNorm = nn.LayerNorm(self.hidden_size)

        if self.loss_type == 'BPR':
            self.loss_fct = BPRLoss()
        elif self.loss_type == 'CE':
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise ValueError('Unsupported loss type')

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight); nn.init.zeros_(module.bias)

    def add_position_embedding(self, item_seq):
        pos_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        pos_ids = pos_ids.unsqueeze(0).expand_as(item_seq)
        return self.item_embedding(item_seq) + self.pos_embedding(pos_ids)

    def forward(self, item_seq, item_seq_len):
        x = self.add_position_embedding(item_seq)
        x = self.LayerNorm(self.dropout(x))
        for blk in self.blocks:
            x = blk(x)
        lengths = item_seq_len - 1
        batch_idx = torch.arange(x.size(0), device=x.device)
        seq_output = x[batch_idx, lengths, :]
        return seq_output

    def calculate_loss(self, interaction):
        seq_output = self.forward(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN])
        if self.loss_type == 'BPR':
            pos_items = interaction[self.POS_ITEM_ID]
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_emb   = self.item_embedding(pos_items)
            neg_emb   = self.item_embedding(neg_items)
            pos_score = (seq_output * pos_emb).sum(dim=-1)
            neg_score = (seq_output * neg_emb).sum(dim=-1)
            loss = self.loss_fct(pos_score, neg_score)
        else:
            test_item  = interaction[self.ITEM_ID]
            logits     = seq_output @ self.item_embedding.weight.t()
            labels     = test_item.view(-1)
            loss       = self.loss_fct(logits, labels)
        return loss

    def predict(self, interaction):
        seq_output = self.forward(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN])
        test_item  = interaction[self.ITEM_ID]
        test_emb   = self.item_embedding(test_item)
        return (seq_output * test_emb).sum(dim=-1)

    def full_sort_predict(self, interaction):
        seq_output = self.forward(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN])
        return seq_output @ self.item_embedding.weight.t()
