import math
import torch
import torch.nn as nn

# WEEK 7 - GENERATIVE AI PROGRAMMING PRACTICAL
# Student: Tejaswini
# Implement Scaled Dot-Product Attention and Multi-Head Attention

torch.manual_seed(42)

def scaled_dot_product_attention(Q, K, V, causal=False):
    scores = torch.matmul(Q, K.transpose(-2, -1))
    d_k = Q.size(-1)
    scores = scores / math.sqrt(d_k)

    if causal:
        seq_len = Q.size(-2)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=Q.device),
            diagonal=1
        ).bool()
        scores = scores.masked_fill(mask, float("-inf"))

    attention_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, V)
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.W_Q = nn.Linear(embed_dim, embed_dim)
        self.W_K = nn.Linear(embed_dim, embed_dim)
        self.W_V = nn.Linear(embed_dim, embed_dim)
        self.W_O = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, causal=False):
        batch_size, seq_len, embed_dim = x.shape

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attention_output, attention_weights = scaled_dot_product_attention(
            Q, K, V, causal
        )

        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(
            batch_size, seq_len, self.embed_dim
        )

        output = self.W_O(attention_output)
        return output, attention_weights


def main():
    print("=" * 58)
    print("GENERATIVE AI PROGRAMMING PRACTICAL")
    print("Student Name: TEJASWINI")
    print("Scaled Dot-Product Attention & Multi-Head Attention")
    print("=" * 58)

    # 1. Scaled Dot-Product Attention
    Q = torch.randn(1, 3, 4)
    K = torch.randn(1, 3, 4)
    V = torch.randn(1, 3, 4)

    output, weights = scaled_dot_product_attention(Q, K, V)

    print("\n1. SCALED DOT-PRODUCT ATTENTION")
    print("-" * 38)
    print("Query Shape:", tuple(Q.shape))
    print("Key Shape:", tuple(K.shape))
    print("Value Shape:", tuple(V.shape))
    print("\nAttention Weights:")
    print(weights)
    print("\nAttention Output:")
    print(output)
    print("Output Shape:", tuple(output.shape))

    # 2. Multi-Head Attention
    print("\n2. MULTI-HEAD ATTENTION")
    print("-" * 38)
    embed_dim = 8
    num_heads = 2
    x = torch.randn(1, 3, embed_dim)

    mha = MultiHeadAttention(embed_dim, num_heads)
    mha_output, mha_weights = mha(x)

    print("Input Shape:", tuple(x.shape))
    print("Number of Heads:", num_heads)
    print("Attention Weights Shape:", tuple(mha_weights.shape))
    print("\nMulti-Head Attention Output:")
    print(mha_output)
    print("Output Shape:", tuple(mha_output.shape))

    print("\n" + "=" * 58)
    print("Program executed successfully - TEJASWINI")
    print("=" * 58)


if __name__ == "__main__":
    main()
