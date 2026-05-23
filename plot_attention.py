import torch
import torch.nn.functional as F
from torch import nn
import tiktoken
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend for saving images
import matplotlib.pyplot as plt
import seaborn as sns
from gpt2 import GPT, GPTConfig, apply_rotary_pos_emb
import numpy as np
import argparse

def load_model(model_path, model_type, scaling_factor=1.0):
    """Load trained model

    Args:
        model_path: checkpoint file path
        model_type: 'softmax' or 'lssar'
        scaling_factor: scaling factor for RoPE scaling (based on sequence length)
    Returns:
        model: loaded GPT model
        config: model configuration
    """
    checkpoint = torch.load(model_path, map_location='cpu')

    # Extract state_dict from checkpoint
    state_dict = checkpoint['model']
    # Remove DDP prefix
    unwanted_prefix = '_orig_mod.'
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    # Infer configuration parameters
    vocab_size = 50257
    n_layer = 12
    n_head = 12
    n_embd = 768

    if model_type == 'softmax':
        free_attn = '0'
        attn_act = 'gelu'
        order = 1
    elif model_type == 'lssar':
        free_attn = '3'
        attn_act = 'gelu'
        order = 15
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    config = GPTConfig(
        block_size=1024,  # Default value, will be overridden
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        free_attn=free_attn,
        attn_act=attn_act,
        scaling_factor=scaling_factor,
        order=order
    )

    model = GPT(config)
    model.load_state_dict(state_dict)
    model.eval()

    return model, config

def get_attention_weights(model, input_ids, device='cpu'):
    """Get attention weights for all layers using forward hooks

    Args:
        model: GPT model
        input_ids: input token ids (shape: [batch_size, seq_len])
        device: computation device

    Returns:
        attention_weights: list of [n_layers], each [n_heads, seq_len, seq_len]
    """
    attention_weights = [None] * model.config.n_layer

    def make_hook(layer_idx):
        def hook_fn(module, inp, out):
            _capture_attention(module, inp, out, layer_idx, attention_weights)
        return hook_fn

    # Register hooks on each layer's attention
    hooks = []
    for i, layer in enumerate(model.transformer.h):
        hook = layer.attn.register_forward_hook(make_hook(i))
        hooks.append(hook)

    # Forward pass to trigger hooks
    with torch.no_grad():
        model(input_ids.to(device), return_logits=False)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    return attention_weights

def _capture_attention(module, inp, out, layer_idx, attention_weights):
    """Hook function captures attention matrix with correct GPT-2 attention computation"""
    # Recalculate attention to get att matrix
    # Note: We need to simulate the complete model computation logic, including gate application

    x, mask, position_ids = inp

    B, T, C = x.size()
    qkv = module.c_attn(x)
    q, k, v = qkv.split(module.n_embd, dim=2)
    k = k.view(B, T, module.n_head, C // module.n_head).transpose(1, 2)
    q = q.view(B, T, module.n_head, C // module.n_head).transpose(1, 2)
    v = v.view(B, T, module.n_head, C // module.n_head).transpose(1, 2)

    length = v.shape[-2]
    device = x.device
    mask = torch.tril(torch.ones(length, length)).view(1, 1, length, length).to(device)
    cos, sin = module.rotary_emb(v, length)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, torch.arange(0, length).unsqueeze(0).to(device))

    if module.att_type == '0':
        att = q @ (k.transpose(-2, -1) * module.scale)
        att = att.masked_fill(mask[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
    elif module.att_type == '3':
        factor = torch.arange(1, length+1).view(1, 1, length, 1).log() * (torch.ones(1) * module.head_dim).log()
        q, k = F.normalize(q, p=2.0, dim=-1), F.normalize(k, p=2.0, dim=-1)
        att = q @ k.transpose(-2, -1)
        att = module.act(att * factor.to(x.device))
        att = att.masked_fill(mask[:,:,:T,:T] == 0, 0)
        att = F.normalize(att, p=1.0, dim=-1)
        att = module.gate(att)

    attention_weights[layer_idx] = att[0].cpu().numpy()

def visualize_attention(input_text, attention_weights, model_type, save_path=None, max_layers=3, max_heads=4, specific_layer=None):
    """Visualize attention weights

    Args:
        input_text: Input text
        attention_weights: list of [n_layers], each [n_heads, seq_len, seq_len]
        model_type: Model type name
        save_path: Path to save the visualization image
        max_layers: Maximum number of layers to visualize for readability
        max_heads: Maximum number of heads per layer to visualize for readability
    """
    full_num_layers = len(attention_weights)
    full_num_heads = attention_weights[0].shape[0]
    seq_len = attention_weights[0].shape[1]

    # Check if a specific layer is specified
    if specific_layer is not None:
        if 0 <= specific_layer < full_num_layers:
            # Show all heads for the specified layer
            layers_to_show = [specific_layer]
            heads_to_show = full_num_heads
            # Select appropriate grid layout for 12 heads: 4 rows 3 columns
            num_layers = 1
            num_heads = full_num_heads
        else:
            print(f"Error: specific_layer {specific_layer} is out of range [0, {full_num_layers-1}]")
            return
    else:
        # Limit number of layers and heads to visualize
        num_layers = min(full_num_layers, max_layers)
        num_heads = min(full_num_heads, max_heads)
        layers_to_show = list(range(num_layers))
        heads_to_show = num_heads

    # Token display
    tokens = input_text.split()
    if len(tokens) != seq_len:
        tokens = [f"{i}" for i in range(seq_len)]  # Use indices if tokenization fails

    # Create plot
    if specific_layer is not None:
        # Special handling: use 4x3 grid layout for all heads of specified layer
        rows, cols = 4, 3
        fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    else:
        fig, axes = plt.subplots(num_layers, num_heads, figsize=(2*num_heads, 2*num_layers))
        if num_layers == 1 and num_heads == 1:
            axes = [[axes]]
        elif num_layers == 1:
            axes = [axes]
        elif num_heads == 1:
            axes = [[ax] for ax in axes]

    # Remove title to keep plot concise
    pass

    for plot_row, actual_layer in enumerate(layers_to_show):
        for head_idx in range(heads_to_show):
            if specific_layer is not None:
                # Use 4x3 grid layout for specified layer
                row_offset = head_idx // 3
                col_offset = head_idx % 3
                ax = axes[row_offset][col_offset]
            else:
                ax = axes[plot_row][head_idx]

            att = attention_weights[actual_layer][head_idx]

            # Clip attention map maximum value to 0.5 to avoid extreme values affecting visualization
            att_clipped = np.clip(att, 0, 0.5)

            # Use natural scale display, colormap adjusts automatically based on data range
            sns.heatmap(att_clipped, ax=ax, cmap='viridis',
                       cbar=False)  # Remove labels and colorbar to make plot more compact

            # Remove all titles to keep plot ultra-concise
            # Remove axis ticks and labels to make subplots more compact
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
        print("You can open the saved image file to view the attention heatmaps")
    else:
        # If no save_path provided, save as temporary file since we can't display in Agg mode
        temp_path = 'temp_attention_plot.png'
        plt.savefig(temp_path, dpi=300, bbox_inches='tight')
        print(f"No save path provided. Saved as {temp_path}")
        print("You can open the saved image file to view the attention heatmaps")

def main():
    parser = argparse.ArgumentParser(description='Visualize GPT-2 attention weights')
    parser.add_argument('--model_type', type=str, choices=['softmax', 'lssar'],
                       default='softmax', help='Model type to use')
    parser.add_argument('--input_text', type=str,
                       default='The attention mechanism in transformer models computes importance scores for each position relative to others, allowing the model to focus on relevant context while processing the input sequence efficiently.',
                       help='Input text to analyze')
    parser.add_argument('--max_length', type=int, default=32,
                       help='Maximum sequence length')
    parser.add_argument('--save_path', type=str, default=None,
                       help='Path to save the visualization')
    parser.add_argument('--max_layers', type=int, default=3,
                       help='Maximum number of layers to visualize (for readability)')
    parser.add_argument('--max_heads', type=int, default=4,
                       help='Maximum number of heads per layer to visualize (for readability)')
    parser.add_argument('--specific_layer', type=int, default=None,
                       help='Specific layer to visualize all heads (overrides max_layers/max_heads)')

    args = parser.parse_args()

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Model path
    model_path = f'./{args.model_type}/ckpt.pt'

    # Encode input text to calculate scaling factor
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(args.input_text)[:args.max_length]
    input_ids = torch.tensor([tokens], dtype=torch.long)

    print(f"Input text: {args.input_text}")
    print(f"Encoded tokens: {tokens}")
    print(f"Sequence length: {len(tokens)}")

    # Calculate scaling factor for DynamicNTKScalingRotaryEmbedding (based on input length / 1024)
    scaling_factor = len(tokens) / 1024
    print(f"Scaling factor for RoPE: {scaling_factor}")

    # Load model with appropriate scaling factor
    print(f"Loading {args.model_type} model from {model_path}")
    try:
        model, config = load_model(model_path, args.model_type, scaling_factor)
        model = model.to(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Set model block_size to match input sequence length
    model.config.block_size = len(tokens)
    # Ensure all transformer layers' block_size are updated
    for block in model.transformer.h:
        block.block_size = len(tokens)

    # Get attention weights
    print("Computing attention weights...")
    attention_weights = get_attention_weights(model, input_ids, device)

    # Visualize
    print("Generating visualization...")
    visualize_attention(args.input_text, attention_weights,
                       args.model_type, args.save_path, args.max_layers, args.max_heads, args.specific_layer)

if __name__ == '__main__':
    main()
