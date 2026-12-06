import torch
from torch import nn
from torch_geometric.nn import GATConv


class SymmetricOperator(nn.Module):
    """
    Deep Sets-style symmetric operator over two atom embeddings,
    conditioned on the bond embedding.
    """

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        hidden_dim: int = 32,
        output_dim: int = 32,
        phi_kwargs: dict | None = None,
        rho_kwargs: dict | None = None,
    ):
        super().__init__()

        phi_kwargs = phi_kwargs or {}
        rho_kwargs = rho_kwargs or {}

        self.phi = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            **phi_kwargs,
        )

        self.rho = nn.Sequential(
            nn.Linear(hidden_dim + bond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            **rho_kwargs,
        )

    def forward(self, h_i, h_j, edge_attr):

        # Shared transformation followed by symmetric aggregation
        atom_features = self.phi(h_i) + self.phi(h_j)

        # Incorporate existing bond information
        features = torch.cat(
            [atom_features, edge_attr],
            dim=-1,
        )

        return self.rho(features)

class BondUpdateLayer(nn.Module):

    def __init__(
        self,
        atom_dim: int = 32,
        bond_dim: int = 32,
        hidden_dim: int = 32,
        output_dim: int = 32,
        operator_kwargs: dict | None = None,
        residual: bool = True,
        **kwargs,
    ):
        super().__init__()

        operator_kwargs = operator_kwargs or {}

        self.symmetric_operator = SymmetricOperator(
            atom_dim=atom_dim,
            bond_dim=bond_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            **operator_kwargs,
        )

        self.residual = residual

        if residual:
            self.residual_projection = (
                nn.Identity()
                if bond_dim == output_dim
                else nn.Linear(bond_dim, output_dim)
            )

        self.norm = nn.LayerNorm(output_dim)

    def forward(self, batch):

        h_i = batch.x[batch.edge_index[0]]
        h_j = batch.x[batch.edge_index[1]]

        updated_bonds = self.symmetric_operator(
            h_i,
            h_j,
            batch.edge_attr,
        )

        if self.residual:
            updated_bonds = (
                updated_bonds +
                self.residual_projection(batch.edge_attr)
            )

        batch.edge_attr = self.norm(updated_bonds)

        return batch


class AtomUpdateLayer(nn.Module):

    def __init__(
        self,
        atom_dim: int = 32,
        bond_dim: int = 32,
        output_dim: int = 32,
        residual: bool = True,
        gat_kwargs: dict | None = None,
    ):
        super().__init__()

        gat_kwargs = dict(gat_kwargs or {})

        # Defaults; explicitly supplied kwargs take precedence.
        gat_kwargs.setdefault("in_channels", atom_dim)
        gat_kwargs.setdefault("out_channels", output_dim)
        gat_kwargs.setdefault("heads", 4)
        gat_kwargs.setdefault("edge_dim", bond_dim)
        gat_kwargs.setdefault("concat", False)

        self.gat = GATConv(**gat_kwargs)

        # Calculate the actual output dimensionality of GATConv
        heads = gat_kwargs["heads"]
        channels = gat_kwargs["out_channels"]
        concat = gat_kwargs["concat"]

        gat_output_dim = channels * heads if concat else channels

        self.output_projection = (
            nn.Identity()
            if gat_output_dim == output_dim
            else nn.Linear(gat_output_dim, output_dim)
        )

        self.residual = residual

        if residual:
            self.residual_projection = (
                nn.Identity()
                if atom_dim == output_dim
                else nn.Linear(atom_dim, output_dim)
            )

        self.norm = nn.LayerNorm(output_dim)

    def forward(self, batch):

        updated_atoms = self.gat(
            batch.x,
            batch.edge_index,
            edge_attr=batch.edge_attr,
        )

        updated_atoms = self.output_projection(updated_atoms)

        if self.residual:
            updated_atoms = (
                updated_atoms +
                self.residual_projection(batch.x)
            )

        batch.x = self.norm(updated_atoms)

        return batch

class JointEmbeddingModel(nn.Module):

    def __init__(
        self,
        num_layers: int = 4,
        atom_dim: int = 32,
        bond_dim: int = 32,
        hidden_dim: int = 64,
        atom_kwargs: dict | None = None,
        bond_kwargs: dict | None = None,
    ):
        super().__init__()

        atom_kwargs = dict(atom_kwargs or {})
        bond_kwargs = dict(bond_kwargs or {})

        self.atom_update_layers = nn.ModuleList([
            AtomUpdateLayer(
                atom_dim=atom_dim,
                bond_dim=bond_dim,
                output_dim=atom_dim,
                **atom_kwargs,
            )
            for _ in range(num_layers)
        ])

        self.bond_update_layers = nn.ModuleList([
            BondUpdateLayer(
                atom_dim=atom_dim,
                bond_dim=bond_dim,
                hidden_dim=hidden_dim,
                output_dim=bond_dim,
                **bond_kwargs,
            )
            for _ in range(num_layers)
        ])

    def forward(self, batch):

        for atom_layer, bond_layer in zip(
            self.atom_update_layers,
            self.bond_update_layers,
        ):
            batch = bond_layer(atom_layer(batch))

        return batch