"""Digital semantic token transmission modules.

Pipeline: token -> gate -> VQ codebook -> index_to_bits -> repetition encode
          -> modulate -> channel -> demodulate -> repetition decode
          -> bits_to_index -> codebook lookup -> classifier.
"""
