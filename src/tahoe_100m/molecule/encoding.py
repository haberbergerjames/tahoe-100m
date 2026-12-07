import torch
import torch.nn as nn
import torch_geometric



class AtomEncoder(nn.Module):
    def __init__(self, embedding_dim=32):
        super().__init__()

        self.atomic_num = nn.Embedding(119, embedding_dim)
        self.chirality = nn.Embedding(8, embedding_dim)
        self.degree = nn.Embedding(16, embedding_dim)
        self.formal_charge = nn.Embedding(11, embedding_dim)
        self.num_hs = nn.Embedding(10, embedding_dim)
        self.hybridization = nn.Embedding(10, embedding_dim)

        # Six categorical features + two boolean features
        self.projection = nn.Linear(
            6 * embedding_dim + 2,
            embedding_dim
        )

    def forward(self, x):

        if x.size(-1) != 8:
            raise ValueError(
                f"Expected 8 atom features, got {x.size(-1)}"
            )

        # Formal charge is signed: -5 ... +5
        charge = x[:, 1].long() + 5

        if torch.any((charge < 0) | (charge >= 11)):
            raise ValueError(
                "Formal charge outside supported range [-5, 5]"
            )

        embeddings = [
            self.atomic_num(x[:, 0].long()),
            self.chirality(x[:, 5].long()),
            self.degree(x[:, 2].long()),
            self.formal_charge(charge),
            self.num_hs(x[:, 3].long()),
            self.hybridization(x[:, 4].long()),
        ]

        booleans = x[:, 6:8].float()

        combined = torch.cat(
            embeddings + [booleans],
            dim=-1
        )

        return self.projection(combined)

class BondEncoder(nn.Module):
    def __init__(self, embedding_dim=32):
        super().__init__()

        self.bond_type = nn.Embedding(5, embedding_dim)
        self.stereo = nn.Embedding(16, embedding_dim)

        # Two embeddings + three boolean features
        self.projection = nn.Linear(
            2 * embedding_dim + 3,
            embedding_dim
        )

    def forward(self, edge_attr):

        if edge_attr.size(-1) != 5:
            raise ValueError(
                f"Expected 5 bond features, got {edge_attr.size(-1)}"
            )

        embeddings = [
            self.bond_type(edge_attr[:, 0].long()),
            self.stereo(edge_attr[:, 4].long()),
        ]

        booleans = edge_attr[:, 1:4].float()

        combined = torch.cat(
            embeddings + [booleans],
            dim=-1
        )

        return self.projection(combined)


class MoleculeEncoder(nn.Module):

    def __init__(
        self,
        atom_embed_dim: int = 32,
        bond_embed_dim: int = 32,
    ):
        super().__init__()

        self.atom_encoder = AtomEncoder(atom_embed_dim)
        self.bond_encoder = BondEncoder(bond_embed_dim)

    def forward(self, graph):

        encoded = graph.clone()

        encoded.x = self.atom_encoder(graph.x)
        encoded.edge_attr = self.bond_encoder(graph.edge_attr)

        return encoded

    def encode_dataset(
        self,
        loader,
        device=None,
        no_grad=False,
    ):

        if device is None:
            device = next(self.parameters()).device

        self.eval() if no_grad else self.train()

        context = (
            torch.no_grad()
            if no_grad
            else torch.enable_grad()
        )

        with context:
            for graph_batch in loader:

                graph_batch = graph_batch.to(device)

                yield self.forward(graph_batch)
