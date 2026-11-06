# Data manipulation
import math
import re

import numpy as np

# ML/DL
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from asoformer.encoding import encode_streams

# ----------------------------------------------------------------------
# Manuscript ablation variants: name -> active feature streams.
# 'nt' (nucleotide identity) is always active and need not be listed
# explicitly when calling ASOFormer.from_features, but is included here
# for documentation completeness.
# ----------------------------------------------------------------------
FEATURE_SETS = {
    "seq_only":       ["nt"],
    "seq_and_struct": ["nt", "ss"],
    "seq_and_mods":   ["nt", "sugar", "backbone"],
    "full":           ["nt", "ss", "sugar", "backbone"],
}


class PositionalEncoding(torch.nn.Module):
    """
    Implements positional encoding to add positional information to token embeddings.

    This layer is commonly used in Transformer models to add information about the
    relative or absolute position of tokens in the sequence, enabling the model
    to consider token order without relying on recurrent connections.

    Args
    ----------
    d_model : int
        The dimensionality of the embedding vectors.
    max_seq_len : int
        The maximum length of the input sequences this encoding can handle.
    dropout : float
        The dropout probability to apply after encoding.
    device : torch.device
    """
    def __init__(self, d_model, max_seq_len=100, dropout=0.1, device=None):
        super().__init__()
        self.device  = device
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_seq_len, d_model).to(device)

        for pos in range(max_seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i]     = math.sin(pos / (10000 ** ((2 * i) / d_model)))
                pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * (i + 1)) / d_model)))

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Adds positional encoding to input embeddings.

        Args
        -------
        x : torch.Tensor  (batch_size, sequence_length, embedding_dim)

        Returns
        -------
        torch.Tensor  (batch_size, sequence_length, embedding_dim)
        """
        with torch.no_grad():
            x       = x * math.sqrt(self.d_model)
            seq_len = x.size(1)
            pe      = self.pe[:, :seq_len]
            x       = x + pe
            return self.dropout(x)


class ASOFormer(nn.Module):
    """
    ASOFormer -- generalized for feature-ablation studies.

    Architecture
    ------------
    Each nucleotide position can be described by up to four parallel feature
    streams, each controlled by a boolean flag:

      - nucleotide identity   (always active; cannot be ablated)
      - secondary structure   use_ss       = True / False
      - sugar modification    use_sugar    = True / False
      - backbone modification use_backbone = True / False

    Only the embedding tables for *active* features are created, so parameter
    counts are honest across ablation conditions. Active embeddings are summed
    at every position before positional encoding, analogous to how BERT sums
    token, segment, and positional embeddings.

    Vocabularies (index 0 reserved as pad / "no feature" in all tables) are
    defined canonically in asoformer.encoding: NT_VOCAB, SS_VOCAB, SUGAR_VOCAB,
    BACKBONE_VOCAB. They are frozen -- they must match the published
    checkpoints' embedding table sizes.

    Processing flow
    ---------------
    1. Embed each strand independently (sum of active tables + positional encoding).
    2. Pass each strand through its own Transformer encoder.
    3. Concatenate the two encoded strands and pass through a cross-sequence encoder.
    4. Pool the combined representation (mean or learned attention weighting).
    5. Map to a scalar prediction through a linear or MLP head.

    Args
    ----
    device              : torch.device
    use_ss              : bool   Include secondary-structure embeddings (default True).
    use_sugar           : bool   Include sugar-modification embeddings (default True).
    use_backbone        : bool   Include backbone-modification embeddings (default True).
    dim_model           : int
    pad_amount          : int
    num_heads           : int
    num_layers          : int
    pe_dropout          : float
    transformer_dropout : float
    dim_feedforward     : int
    head                : str   'mlp' for a two-layer GELU head, else single linear.
    head_dropout        : float
    """

    def __init__(
        self,
        device,
        use_ss=True,
        use_sugar=True,
        use_backbone=True,
        dim_model=16,
        pad_amount=30,
        num_heads=2,
        num_layers=2,
        pe_dropout=0.1,
        transformer_dropout=0.1,
        dim_feedforward=512,
        head=None,
        head_dropout=0.1,
    ):
        super().__init__()
        self.num_layers  = num_layers
        self.dim_model   = dim_model
        self.pad_amount  = pad_amount
        self.device      = device
        self.use_ss      = use_ss
        self.use_sugar   = use_sugar
        self.use_backbone = use_backbone

        # ------------------------------------------------------------------
        # Embedding tables -- only created for active features so that
        # parameter counts are comparable across ablation conditions.
        # ------------------------------------------------------------------
        self.emb_nt = nn.Embedding(6, dim_model, padding_idx=0, device=device)

        if self.use_ss:
            self.emb_ss = nn.Embedding(4, dim_model, padding_idx=0, device=device)
        if self.use_sugar:
            self.emb_sugar = nn.Embedding(6, dim_model, padding_idx=0, device=device)
        if self.use_backbone:
            self.emb_backbone = nn.Embedding(3, dim_model, padding_idx=0, device=device)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(dim_model, device=device, dropout=pe_dropout)

        # Attention pooling (used when pooling='weighted')
        self.attention_pool = nn.Sequential(
            nn.Linear(dim_model, dim_model // 2, device=device),
            nn.Tanh(),
            nn.Linear(dim_model // 2, 1, device=device),
        )

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            device=device,
            dropout=transformer_dropout,
        )

        self.transformer_encoder  = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.transformer_encoder2 = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.transformer_encoder3 = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output head
        if head == 'mlp':
            self.classifier = nn.Sequential(
                nn.Linear(dim_model, dim_model, device=device),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(dim_model, 1, device=device),
            )
        else:
            self.classifier = nn.Linear(dim_model, 1, device=device)

    # ------------------------------------------------------------------
    # Class-level factory
    # ------------------------------------------------------------------

    @classmethod
    def from_features(cls, features, **kwargs):
        """
        Convenience constructor that accepts a list of active feature names.

        Parameters
        ----------
        features : list[str]
            Any subset of ['nt', 'ss', 'sugar', 'backbone'].
            'nt' (nucleotide identity) is always active and need not be listed.
        **kwargs
            Forwarded to __init__.

        Example
        -------
        >>> model = ASOFormer.from_features(
        ...     features=['nt', 'ss'],
        ...     device=device,
        ...     dim_model=64,
        ... )
        """
        return cls(
            use_ss       = 'ss'       in features,
            use_sugar    = 'sugar'    in features,
            use_backbone = 'backbone' in features,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def encode_and_load(
        self,
        seqs1, ss1, seqs2, ss2,
        sugar_mods1=None,
        backbone_mods1=None,
        sugar_mods2=None,
        backbone_mods2=None,
        batch_size=3000,
        shuffle=False,
        labels=None,
    ):
        """
        Encode two sets of sequences and return a DataLoader.

        The ASO strand (seqs1) accepts sugar_mods1 and backbone_mods1.
        The target strand (seqs2) carries no chemical modifications by default;
        sugar_mods2 / backbone_mods2 can be supplied if needed but will otherwise
        be filled with zeros (index 0 = 'no modification').

        Each batch yields tensors in the order:
            nt1, ss1, sugar1, bb1, nt2, ss2, sugar2, bb2 [, labels]

        Note: all eight feature tensors are always included in the batch regardless
        of which feature flags are active, keeping the DataLoader interface uniform.
        The forward pass simply ignores tensors for inactive features.
        """
        pad_amount = self.pad_amount
        device     = self.device

        nt1, ss1_enc, sg1, bb1 = encode_streams(
            seqs1, ss1, sugar_mods1, backbone_mods1, pad_amount
        )
        nt2, ss2_enc, sg2, bb2 = encode_streams(
            seqs2, ss2, sugar_mods2, backbone_mods2, pad_amount
        )

        def _t(arr):
            return torch.tensor(arr, dtype=torch.long, device=device)

        tensors = [_t(nt1), _t(ss1_enc), _t(sg1), _t(bb1),
                   _t(nt2), _t(ss2_enc), _t(sg2), _t(bb2)]

        if labels is not None:
            tensors.append(torch.tensor(labels, dtype=torch.float32, device=device))

        return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

    def predict_inhibition(self, loader, pooling='mean'):
        self.eval()
        preds = []
        with torch.no_grad():
            for batch in loader:
                nt1, ss1, sg1, bb1, nt2, ss2, sg2, bb2 = batch[:8]
                out = self(nt1, ss1, sg1, bb1, nt2, ss2, sg2, bb2, pooling=pooling)
                preds.append(out.cpu().numpy())
        return np.concatenate(preds)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _embed(self, nt, ss, sugar, backbone):
        """
        Sum the embeddings for all *active* features into a single
        (batch, seq_len, dim_model) tensor, then apply positional encoding.

        Inactive features (controlled by use_ss / use_sugar / use_backbone)
        have no embedding table and contribute nothing to the sum, ensuring
        that ablated features have zero influence on the representation.
        """
        x = self.emb_nt(nt)

        if self.use_ss:
            x = x + self.emb_ss(ss)
        if self.use_sugar:
            x = x + self.emb_sugar(sugar)
        if self.use_backbone:
            x = x + self.emb_backbone(backbone)

        return self.pos_encoder(x)

    def forward(
        self,
        x_nt1, x_ss1, x_sugar1, x_bb1,
        x_nt2, x_ss2, x_sugar2, x_bb2,
        pooling='mean',
    ):
        """
        Forward pass through ASOFormer.

        Parameters
        ----------
        x_nt1, x_ss1, x_sugar1, x_bb1 : LongTensor (batch, seq_len)
            Feature indices for sequence 1 (ASO strand).
        x_nt2, x_ss2, x_sugar2, x_bb2 : LongTensor (batch, seq_len)
            Feature indices for sequence 2 (target strand).
            Note: ss / sugar / backbone tensors for inactive features are
            accepted but ignored; this keeps the call signature uniform.
        pooling : str
            'mean'     -- masked mean over valid (non-pad) positions
            'weighted' -- learned attention-weighted sum

        Returns
        -------
        torch.Tensor of shape (batch,)
        """
        # Padding masks: True where position is pad (nt == 0)
        x_1_mask = (x_nt1 == 0)
        x_2_mask = (x_nt2 == 0)

        # Embed each strand (sum of active feature embeddings + positional encoding)
        x_1_emb = self._embed(x_nt1, x_ss1, x_sugar1, x_bb1)
        x_2_emb = self._embed(x_nt2, x_ss2, x_sugar2, x_bb2)

        # Independent contextual encoding per strand
        x_1_enc = self.transformer_encoder( x_1_emb, src_key_padding_mask=x_1_mask)
        x_2_enc = self.transformer_encoder2(x_2_emb, src_key_padding_mask=x_2_mask)

        # Concatenate along the sequence dimension for cross-sequence encoding
        x_3      = torch.cat((x_1_enc, x_2_enc), dim=1)
        x_3_mask = torch.cat((x_1_mask, x_2_mask), dim=1).bool()

        x_3_enc = self.transformer_encoder3(x_3, src_key_padding_mask=x_3_mask)

        # Pooling
        if pooling == 'mean':
            mask     = (~x_3_mask).unsqueeze(-1)                            # (batch, seq, 1)
            x_3_pool = (x_3_enc * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        elif pooling == 'weighted':
            attn_scores  = self.attention_pool(x_3_enc).squeeze(-1)         # (batch, seq)
            attn_scores  = attn_scores.masked_fill(x_3_mask, float('-inf'))
            attn_weights = torch.softmax(attn_scores, dim=1)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
            x_3_pool     = torch.sum(x_3_enc * attn_weights.unsqueeze(-1), dim=1)

        logits = self.classifier(x_3_pool)
        return logits.squeeze(-1)


def load_checkpoint(path, device="cpu"):
    """Load a published checkpoint into the unified model with strict=True.

    The published checkpoints are bare state_dicts with no stored config, so
    the architecture is recovered from tensor shapes, except num_heads,
    pad_amount, and pooling, which no tensor shape encodes (see the task
    notes).
    """
    blob = torch.load(path, map_location=device)
    state = blob.get("state_dict", blob) if isinstance(blob, dict) else blob

    # Key names verified against the real checkpoints (see Step 1). Fail with
    # one clear message naming what was expected, rather than surfacing a
    # confusing IndexError/KeyError/ValueError from deeper in this function --
    # this is a public interface that later tasks call directly.
    required = ("emb_nt.weight", "transformer_encoder.layers.0.linear1.weight")
    if not isinstance(state, dict) or any(k not in state for k in required):
        raise ValueError(
            f"{path} does not look like an ASOFormer state_dict. Expected keys "
            f"{required}. Got a {type(state).__name__}"
            + (f" with {len(state)} keys." if isinstance(state, dict) else ".")
        )

    dim_model = int(state["emb_nt.weight"].shape[1])
    num_layers = 1 + max(
        int(m.group(1))
        for k in state
        if (m := re.search(r"^transformer_encoder\.layers\.(\d+)\.", k))
    )
    dim_feedforward = int(state["transformer_encoder.layers.0.linear1.weight"].shape[0])

    # Constructor arguments only. NOTE: `pooling` is NOT a constructor
    # parameter -- it is an argument to forward(), whose default is already
    # "mean", matching the published models. Passing it here raises TypeError.
    init_kwargs = {
        "dim_model": dim_model,
        # NOT inferable. pos_encoder.pe is a fixed (1, 100, d) buffer because
        # PositionalEncoding is built without pad_amount (max_seq_len=100), so
        # its shape reports the buffer size, not the padding width. The training
        # script also omitted pad_amount, so training ran at this constructor
        # default of 30, and encode_streams centre-pads to it. Reading 100 off
        # the pe buffer would shift every sequence's positional encoding.
        "pad_amount": 30,
        "num_layers": num_layers,
        "dim_feedforward": dim_feedforward,
        # Not recoverable from any tensor shape: MultiheadAttention's in_proj is
        # (3*embed_dim, embed_dim) for any head count. Hardcoded to 2 in the
        # training script, hence absent from every metrics CSV.
        "num_heads": 2,
        "head": "mlp" if "classifier.3.weight" in state else "linear",
        # Dropout is inactive under eval(); values do not affect loaded weights.
        "pe_dropout": 0.0,
        "transformer_dropout": 0.0,
        "head_dropout": 0.0,
    }

    model = ASOFormer.from_features(
        FEATURE_SETS["full"], device=torch.device(device), **init_kwargs
    )
    model.load_state_dict(state, strict=True)

    # Returned metadata includes pooling for callers that want it explicit,
    # even though it is not a constructor argument. attention_pool is built
    # unconditionally, so pooling is not inferable from the state dict; the
    # published models used mean pooling.
    hparams = {**init_kwargs, "pooling": "mean"}
    return model, hparams
