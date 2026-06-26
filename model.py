"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    # TODO: build a token-to-id dict with specials first, then corpus tokens in first-seen order.
    token2id = {}
    curr_idx = 0
    for t in specials:
        token2id[t] = curr_idx
        curr_idx += 1
    
    for sentence in sentences:
        for t in sentence.split():
            if t not in token2id:
                token2id[t] = curr_idx
                curr_idx += 1
    return token2id

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    # TODO: build the inverse id-to-token dictionary from token_to_id
    return {idx:t for t, idx in token_to_id.items()}

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    # TODO: convert whitespace tokens of `sentence` to ids via `token_to_id`, using `unk_token`'s id for OOV
    return [token_to_id.get(t, token_to_id[unk_token]) for t in sentence.split()]

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    # TODO: map each id in ids to its token string via id_to_token and return the list
    return [id_to_token[i] for i in ids ]

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    # TODO: return a list of length exactly max_len, padding with pad_id or truncating.
    if len(ids) > max_len:
        return ids[:max_len]
    else:
        return ids + [pad_id]*(max_len - len(ids))

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor
    return torch.tensor(padded_sequences, dtype=torch.long)

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    # TODO: rescale embeddings by sqrt(d_model) as in the original Transformer paper
    return embeddings*math.sqrt(d_model)

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    # TODO: return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    w = -(math.log(10000)/d_model)
    return torch.exp(torch.tensor([2*i*w for i in range(d_model // 2)]))

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    # TODO: build a column vector of position indices from 0 to max_len-1
    return torch.arange(max_len).unsqueeze(-1).float()

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    # TODO: write sin(position * div_term) into the even-indexed columns of pe and return it
    pe[:, ::2] = torch.sin(position*div_term)
    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    # TODO: fill the odd-indexed columns of pe with cos(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix
    pe = torch.zeros(max_len, d_model)
    position = build_position_index_column(max_len) # max_len x 1
    div_term = compute_positional_div_term(d_model) # d_model
    pe[:, ::2] = torch.sin(position*div_term) # max_len x d_model // 2
    pe[:, 1::2] = torch.cos(position*div_term) # max_len x d_model // 2
    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    B, L, d_model = embedded_batch.size()
    return embedded_batch + positional_encoding[:L, :]

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    ret = token_ids != pad_id
    B, L = token_ids.size()
    return ret.view(B, 1,1, L)

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    return torch.ones(seq_len, seq_len).tril().bool().view(1,1,seq_len, seq_len)

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    return padding_mask * causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    return query @ key.transpose(-1,-2)

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores/math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    # TODO: replace blocked positions of scores with negative infinity
    while mask.dim() < scores.dim():
        mask = mask.unsqueeze(1)
    return torch.where(mask, scores, -torch.inf)

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    scores_max = torch.max(masked_scores, dim=-1, keepdim=True)[0]
    exp_scores = torch.exp(masked_scores - scores_max)
    sum_exp = torch.sum(exp_scores, dim=-1, keepdim=True)
    att_wt = exp_scores / (sum_exp + 1e-9)
    att_wt = torch.nan_to_num(att_wt, nan=0.0)
    return att_wt

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values
    att_score = compute_raw_attention_scores(query, key)
    
    att_score = scale_attention_scores(att_score, query.size()[-1])
    if mask is not None:
        att_score = mask_attention_scores_with_neg_inf(att_score, mask)
    att_wt = softmax_attention_weights(att_score)
    o = apply_attention_weights_to_values(att_wt, value)
    return o, att_wt

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    B, L, d_model = tensor.size()
    return tensor.view(B, L, num_heads, d_model // num_heads)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    return split_tensor.transpose(1,2)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    B, num_heads, L, d_k = multi_head_tensor.size()
    a = multi_head_tensor.transpose(1,2)
    return  a.reshape(B, L, -1)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    h = x @ weight.T 
    if bias is not None:
        h += bias
    return h

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    return (apply_linear_projection(x, w_q, b_q),
    apply_linear_projection(x, w_k, b_k),
    apply_linear_projection(x, w_v, b_v)
    )

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    q_h = split_last_dim_into_heads(q, num_heads)
    q_h = transpose_heads_before_sequence(q_h)
    k_h = split_last_dim_into_heads(k, num_heads)
    k_h = transpose_heads_before_sequence(k_h)
    v_h = split_last_dim_into_heads(v, num_heads)
    v_h = transpose_heads_before_sequence(v_h)

    return q_h, k_h, v_h

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)
    return scaled_dot_product_attention(q_h, k_h, v_h, mask)

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    o_h = merge_heads_back_to_model_dim(context)
    o = o_h @ w_o.T 
    if b_o is not None:
        o += b_o
    return o

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.
    q, k, v = (apply_linear_projection(query, w_q, bias=None),
        apply_linear_projection(key, w_k, bias=None),
        apply_linear_projection(value, w_v, bias=None)
    )
    
    q_h, k_h, v_h = split_qkv_into_heads(q, k, v, num_heads)
    context, _ = scaled_dot_product_attention(q_h, k_h, v_h, mask)
    
    o = merge_heads_and_project_output(context, w_o, b_o=None)
    
    return o

# Step 32 - apply_ffn_first_linear_and_relu
def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    return torch.relu(x @ w1 + b1)

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    return hidden @ w2 + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    h = apply_ffn_first_linear_and_relu(x, w1, b1)
    return apply_ffn_second_linear(h, w2, b2)

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    return torch.mean(x, dim = -1, keepdim=True), torch.var(x, dim = -1, unbiased=False, keepdim=True)

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    m, v = compute_layer_norm_mean_and_variance(x)

    x_ = (x-m) / torch.sqrt(v + eps )
    return x_*gamma + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    return normalize_and_scale_with_gamma_beta(
        residual_input + sublayer_output, 
        gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    return (x * keep_mask) / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    o = assemble_multi_head_attention_forward(x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask)
    h = apply_residual_add_and_norm(x, o, gamma, beta)
    return h

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.
    h = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    return apply_residual_add_and_norm(x, h, gamma, beta)

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.
    if len(layer_params) == 0:
        return x
    h1 = encoder_layer_self_attention_sublayer(x, 
            layer_params['w_q'], layer_params['w_k'],layer_params['w_v'],layer_params['w_o'],
            layer_params['attn_gamma'], layer_params['attn_beta'], 
            num_heads, src_mask)
    h2 = encoder_layer_feed_forward_sublayer(h1, 
                layer_params['w1'], layer_params['b1'],
                    layer_params['w2'], layer_params['b2'],
                    layer_params['ffn_gamma'], layer_params['ffn_beta'])        
    return h2

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    h = x
    for encoder_layer_params in encoder_layer_params_list:
        if len(encoder_layer_params) > 0:
            h = assemble_encoder_layer(h, encoder_layer_params, 
                num_heads, src_mask)
    return h

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    h = assemble_multi_head_attention_forward(y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask)
    return apply_residual_add_and_norm(y, h, gamma, beta)

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    h = assemble_multi_head_attention_forward(y, encoder_output, encoder_output, w_q, w_k, w_v, w_o, num_heads, src_mask)
    return apply_residual_add_and_norm(y, h, gamma, beta)

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    h = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    return apply_residual_add_and_norm(y, h, gamma, beta)

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN."""
    # TODO: chain the three decoder sublayers using params from layer_params.
    if len(layer_params) == 0:
        return y
    
    h = decoder_layer_masked_self_attention_sublayer(y, 
        layer_params['w_q_self'], layer_params['w_k_self'],
        layer_params['w_v_self'],
        layer_params['w_o_self'],
        layer_params['self_gamma'], 
        layer_params['self_beta'], 
        num_heads, tgt_mask)
        
    h_cross = decoder_layer_cross_attention_sublayer(
        h, encoder_output,
        layer_params['w_q_cross'], 
        layer_params['w_k_cross'],
        layer_params['w_v_cross'],
        layer_params['w_o_cross'],
        layer_params['cross_gamma'], layer_params['cross_beta'], 
        num_heads, 
        src_mask
    )
    return  decoder_layer_feed_forward_sublayer(h_cross, 
        layer_params['w1'], layer_params['b1'],
                layer_params['w2'], layer_params['b2'],
                 layer_params['ffn_gamma'], layer_params['ffn_beta'])

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    h = y
    for decoder_layer_params in decoder_layer_params_list:
        if len(decoder_layer_params) > 0:
            h = assemble_decoder_layer(h, encoder_output, 
                decoder_layer_params, num_heads, src_mask, tgt_mask)
    return h

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    return apply_linear_projection(decoder_output, 
        output_projection_weight, 
        output_projection_bias)

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    return token_embedding_weight.t()

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.
    scores_max = torch.max(logits, dim=-1, keepdim=True)[0]
    stable_score = logits - scores_max
    exp_scores = torch.exp(stable_score)
    sum_exp = torch.sum(exp_scores, dim=-1, keepdim=True)

    return stable_score - torch.log(sum_exp)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, 
    num_heads, pad_id):
   # TODO: embed src+tgt, add PE, build masks, run encoder/decoder, project to log probs.
   if 'token_embedding' in model_params:
     src_embedding = model_params['token_embedding']
     tgt_embedding = model_params['token_embedding']
   else:
     src_embedding = model_params['src_embedding']
     tgt_embedding = model_params['tgt_embedding']
   #output_projection, 
   _, d_model = src_embedding.size()
   
   src_max_len = max([len(src_id) for src_id in src_ids.tolist()])
   tgt_max_len = max([len(tgt_id) for tgt_id in tgt_ids.tolist()])
   
   max_len = src_max_len + tgt_max_len
   
   padded_sequences = [pad_id_sequence(src_id, src_max_len, pad_id) for src_id in src_ids.tolist()]
   src_batch = stack_padded_sequences_to_batch(padded_sequences)

   padded_sequences = [pad_id_sequence(tgt_id, tgt_max_len, pad_id) for tgt_id in tgt_ids.tolist()]
   tgt_batch = stack_padded_sequences_to_batch(padded_sequences)
   
   #embed both sides,
   
   src_embd = src_embedding[src_batch]
   tgt_embd = tgt_embedding[tgt_batch]
   src_embd = scale_embeddings_by_sqrt_d_model(src_embd, d_model)
   tgt_embd = scale_embeddings_by_sqrt_d_model(tgt_embd, d_model)

   #add sinusoidal positional encoding, 
   pe = build_sinusoidal_positional_encoding(max_len, d_model)

   src_embd = add_positional_encoding_to_embeddings(src_embd, pe)
   tgt_embd = add_positional_encoding_to_embeddings(tgt_embd, pe)
   
   #build the source padding mask and the combined target padding-plus-causal mask, 
   src_mask = build_padding_mask(src_batch, pad_id)

   tgt_pad_mask = build_padding_mask(tgt_batch, pad_id)
   tgt_causal_mask = build_causal_mask(tgt_max_len)
   
   tgt_mask = combine_padding_and_causal_masks(tgt_pad_mask, 
      tgt_causal_mask)
   
   #run the encoder and decoder stacks, 
   encoder_output = stack_encoder_layers(src_embd, 
        model_params['encoder_layers'], num_heads, src_mask)
   
   decoder_output = stack_decoder_layers(tgt_embd, encoder_output, 
        model_params['decoder_layers'],
        num_heads, src_mask, tgt_mask)
   
   #project to vocabulary logits, 
   logits = apply_final_output_projection(decoder_output, model_params['output_projection'])
   #and return log probabilities.
   return apply_log_softmax_over_vocab(logits)

# Step 52 - init_encoder_layer_parameters
import torch
import math

def create_weight(fan_in, fan_out):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    t = torch.empty(fan_out, fan_in, dtype=torch.float32)
    torch.nn.init.uniform_(t, -limit, limit)
    t.requires_grad = True
    return t
def create_bias(dim):
    t = torch.zeros(dim, dtype=torch.float32)
    t.requires_grad = True
    return t

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""
    # TODO: allocate w_q, w_k, w_v, w_o, w1, b1, w2, b2, attn_gamma, attn_beta, ffn_gamma, ffn_beta.
    ret = {}
    ret['w_q'] = create_weight(d_model, d_model)
    ret['w_k'] = create_weight(d_model, d_model)
    ret['w_v'] = create_weight(d_model, d_model)
    ret['w_o'] = create_weight(d_model, d_model)
    
    ret['w1'] =  create_weight(d_ff, d_model)
    ret['b1'] =  create_bias(d_ff)

    ret['w2'] =  create_weight(d_model, d_ff)
    ret['b2'] =  create_bias(d_model)

    ret['attn_gamma'] = torch.ones(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['attn_beta'] = torch.zeros(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['ffn_gamma'] = torch.ones(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['ffn_beta'] = torch.zeros(d_model,
        dtype=torch.float32, requires_grad=True)
    return ret

# Step 53 - init_decoder_layer_parameters
import torch


def create_weight(fan_in, fan_out):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    t = torch.empty(fan_out, fan_in, dtype=torch.float32)
    torch.nn.init.uniform_(t, -limit, limit)
    t.requires_grad = True
    return t
def create_bias(dim):
    t = torch.zeros(dim, dtype=torch.float32)
    t.requires_grad = True
    return t

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # TODO: return a dict of requires_grad tensors for one decoder layer
    
    ret = {}
    ret['w_q_self'] = create_weight(d_model, d_model)
    ret['w_k_self'] = create_weight(d_model, d_model)
    ret['w_v_self'] = create_weight(d_model, d_model)
    ret['w_o_self'] = create_weight(d_model, d_model)

    ret['w_q_cross'] = create_weight(d_model, d_model)
    ret['w_k_cross'] = create_weight(d_model, d_model)
    ret['w_v_cross'] = create_weight(d_model, d_model)
    ret['w_o_cross'] = create_weight(d_model, d_model)
    
    ret['w1'] =  create_weight(d_ff, d_model)
    ret['b1'] =  create_bias(d_ff)

    ret['w2'] =  create_weight(d_model, d_ff)
    ret['b2'] =  create_bias(d_model)

    ret['self_gamma'] = torch.ones(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['self_beta'] = torch.zeros(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['cross_gamma'] = torch.ones(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['cross_beta'] = torch.zeros(d_model,
        dtype=torch.float32, requires_grad=True)

    ret['ffn_gamma'] = torch.ones(d_model,
        dtype=torch.float32, requires_grad=True)
    ret['ffn_beta'] = torch.zeros(d_model,
        dtype=torch.float32, requires_grad=True)
    return ret

# Step 54 - init_embedding_and_projection_parameters
import torch
def get_embd_wt(vocab_size, d_model):
    t = torch.empty(vocab_size, d_model, dtype=torch.float32)
    torch.nn.init.uniform_(t, -1., 1.)
    t.requires_grad = True
    return t
def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""
    # TODO: allocate three (vocab_size, d_model) tensors with requires_grad=True
    

    ret = {}
    ret['src_embedding'] = get_embd_wt(vocab_size, d_model)
    ret['tgt_embedding'] = get_embd_wt(vocab_size, d_model)
    ret['token_embedding']  = ret['src_embedding'] 
    if tie_weights:
        ret['output_projection'] = ret['tgt_embedding'] 
    else:
        ret['output_projection'] = get_embd_wt(vocab_size, d_model)
    return ret

# Step 55 - collect_model_parameters_into_list
import torch

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    # TODO: walk the encoder, decoder, and embedding dicts and return a flat deduped list of tensors
    ret = []
    for encoder_layer_param in encoder_layer_params:
        for k, v in encoder_layer_param.items():
            ret.append(v)
    for decoder_layer_param in decoder_layer_params:
        for k, v in decoder_layer_param.items():
            ret.append(v)

    
    for k, v in embedding_params.items():
        if k != 'output_projection' or (embedding_params['output_projection'] is not embedding_params['tgt_embedding']):
            ret.append(v)
    
    return ret

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    # TODO: prepend start_token_id and drop the last column so output shape matches target_ids
    ret = torch.zeros_like(target_ids)
    ret[:, 1:] = target_ids[:, :-1]
    ret[:,0] = start_token_id
    return ret

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    # TODO: return the Noam warmup learning rate for the given step.
    return d_model**-0.5 * min(step**-0.5, step*warmup_steps**-1.5)

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    # TODO: return a float tensor of `shape` filled with epsilon / (vocab_size - 2).
    return torch.ones(shape, dtype=torch.float)*(epsilon/(vocab_size-2))

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""
    # TODO: write the confidence value at each gold token id along the vocab axis
    t = smoothed_distribution.clone()
    batch_size, tgt_seq = gold_token_ids.size()
    
    # 2. Step through every batch and sequence position manually
    t[torch.arange(batch_size).unsqueeze(1), torch.arange(tgt_seq).unsqueeze(0), gold_token_ids] = confidence
    return t

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    # TODO: zero the pad column and the rows where the gold token equals pad_id
    dist = smoothed_distribution.clone()
    dist[..., pad_id] = 0.0
    pad_mask = (gold_token_ids == pad_id)
    dist[pad_mask] = 0.0
    
    return dist

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed KL loss over all (batch, time, vocab) entries."""
    # TODO: combine log_probabilities with the smoothed target distribution into a scalar loss
    kl = torch.sum(smoothed_distribution*log_probabilities)
    return -kl if kl != 0 else kl

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # TODO: divide total_loss by the count of non-pad tokens in gold_token_ids
    denom = torch.sum(gold_token_ids != pad_id)
    if denom > 0:
        return total_loss / denom
    else:
        return total_loss #denom*0.0

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # TODO: argmax over vocab, compare to gold, average over non-pad positions only
    mask = (gold_token_ids != pad_id)
    denom = torch.sum(mask)
    if denom > 0:
        label_match = (gold_token_ids == log_probabilities.argmax(dim=-1))
        num = torch.sum( label_match * mask)
        return num / denom
    else:
        return denom*0.0

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    # TODO: allocate zero buffers for first and second moments, plus step counter
    ret = {}
    ret['t'] = 0
    ret['m'] = [torch.zeros_like(p) for p in parameter_list]
    ret['v'] = [torch.zeros_like(p) for p in parameter_list]
    return ret

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    # TODO: apply the Adam first-moment EMA update and return the new tensor
    m_next = beta1 * m_prev + (1-beta1)*grad
    m_next.requires_grad = False
    return m_next

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    # TODO: apply Adam's EMA update for the second moment of the gradient
    v_t = beta2*v_prev + (1-beta2)*grad**2
    v_t.require_grad = False
    return v_t

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""
    # TODO: divide each moment by (1 - beta**step) using its respective beta
    return m_t / (1-beta1**step), v_t / (1-beta2**step)

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):
    # TODO: increment t, then for each param with a grad update m, v, bias-correct, and subtract delta in place.
    step = optimizer_state['t']
    step += 1
    optimizer_state['t'] = step
    for i in range(len(parameter_list)):
        p = parameter_list[i]
        if p.requires_grad and p.grad is not None:
            m_prev = optimizer_state['m'][i]
            v_prev = optimizer_state['v'][i]
            
            grad = p.grad
            m_t = update_adam_first_moment(m_prev, grad, beta1)
            v_t = update_adam_second_moment(v_prev, grad, beta2)
            m_hat, v_hat = apply_adam_bias_correction(m_t, v_t, beta1, beta2, step)
            with torch.no_grad():
                optimizer_state['m'][i] = m_t
                optimizer_state['v'][i] = v_t
                
                p -= learning_rate*(m_hat / (v_hat**0.5 + epsilon))
                
    return optimizer_state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    # TODO: clear the accumulated gradient on every parameter tensor in the list
    for i in range(len(parameter_list)):
        p = parameter_list[i]
        if p.requires_grad and p.grad is not None:
            p.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    # TODO: shift targets right, run the forward pass, build smoothed targets, and average the KL loss over non-pad tokens.
    gold_token_ids = shift_targets_right_with_start_token(tgt_batch, config['start_id'])
    log_probabilities = run_transformer_forward(src_batch, tgt_batch, model_params, 
        config['num_heads'],config['pad_id'])

    smoothed_distribution = build_uniform_smoothing_distribution(log_probabilities.size(), 
        config['vocab_size'], 1-config['smoothing'])
    smoothed_distribution1 = set_confidence_on_gold_tokens(smoothed_distribution, 
        gold_token_ids, config['smoothing'])
    smoothed_distribution2 = zero_pad_column_and_pad_token_rows(smoothed_distribution1, 
        gold_token_ids, config['pad_id'])
    total_kl_loss = compute_label_smoothed_kl_loss(log_probabilities, 
        smoothed_distribution2)
    avg_loss = average_loss_over_non_pad_tokens(total_kl_loss,
         gold_token_ids, config['pad_id'])
    #avg_loss = torch.tensor([1])
    return avg_loss

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config):
    """Run one training iteration: zero grads, forward, backward, Noam LR, Adam step.

    Returns the scalar loss value for the step as a Python float.
    """
    # TODO: zero grads, compute loss, backward, look up Noam LR, apply Adam step
    #clear stale gradients, 
    zero_all_parameter_gradients(parameter_list)
    #run the forward pass through
    avg_kl_loss = compute_batch_training_loss(src_batch, tgt_batch, model_params, config)
    #backpropagate,
    avg_kl_loss.backward() 
    #look up the Noam learning rate for step_number
    learning_rate = compute_noam_learning_rate(step_number,
            config['d_model'], 
            config['warmup_steps'])
    optimizer_state = apply_adam_step_to_all_parameters(parameter_list, 
        optimizer_state, 
        learning_rate, 
        beta1=config.get('beta1', 0.9), 
        beta2=config.get('beta2', 0.98), 
        epsilon=config.get('epsilon',1e-9))

    return avg_kl_loss.item()

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""
    # TODO: iterate for num_steps steps, calling run_training_step_with_backprop each time
    n = len(batches)
    loss_values = []
    for step_number in range(1, num_steps+1):
        idx = (step_number - 1) % n
        src_batch, tgt_batch = batches[idx]
        loss = run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config)
        loss_values.append(loss)
        #loss_values.append(src_batch)
    return loss_values

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    # TODO: pick the next greedy token id by taking the argmax over the vocab axis
    return final_step_logits.argmax(dim=-1, keepdim=False)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    # TODO: return the Google NMT length penalty for the given sequence_length and alpha.
    return ((5+sequence_length)/6) ** alpha

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    # TODO: add each beam's running log-prob to its row of next-token log probs.
    return beam_scores.unsqueeze(-1) + next_token_log_probs

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    # TODO: pick the top k (beam_index, token_id, score) triples from candidate_scores
    scores, indices = torch.topk(candidate_scores.view(-1), k=k)
    beam_indices, token_ids = torch.unravel_index(indices, candidate_scores.shape)
    return {
        'beam_indices':beam_indices,
        'token_ids':token_ids,
        'scores':scores
    }

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # TODO: gather parent beam rows and append the new token ids as the last column
    
    return torch.cat((beam_sequences[beam_indices], token_ids.unsqueeze(-1)),
        dim=1)

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    # TODO: return updated boolean finished flags for each beam given the new token ids
    return torch.logical_or(finished_flags, token_ids == end_token_id)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    # TODO: return the finished beam with the highest length-penalized score
    n = len(finished_scores)
    len_penalty = [finished_scores[i]/compute_length_penalty(len(finished_sequences[i]), alpha) 
                        for i in range(n)]
    idx = max(range(n), key= lambda i: len_penalty[i])
    return {
        'sequence':finished_sequences[idx],
        'score': len_penalty[idx]
    }

