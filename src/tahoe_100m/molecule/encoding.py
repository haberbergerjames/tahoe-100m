import torch
import torch.nn as nn
import torch_geometric


class AtomEncoder(nn.Module):
    def __init__(self, embedding_dim=32):
        super().__init__()

        self.atomic_num = nn.Embedding(119, embedding_dim)
        self.chirality = nn.Embedding(8, embedding_dim)
        self.degree = nn.Embedding(11, embedding_dim)
        self.formal_charge = nn.Embedding(11, embedding_dim)
        self.num_hs = nn.Embedding(9, embedding_dim)
        self.radical_electrons = nn.Embedding(5, embedding_dim)
        self.hybridization = nn.Embedding(8, embedding_dim)

        self.projection = nn.Linear(
            7 * embedding_dim + 2,
            embedding_dim
        )

    def forward(self, x):
        embeddings = [
            self.atomic_num(x[:, 0]),
            self.chirality(x[:, 1]),
            self.degree(x[:, 2]),
            self.formal_charge(x[:, 3]),
            self.num_hs(x[:, 4]),
            self.radical_electrons(x[:, 5]),
            self.hybridization(x[:, 6]),
        ]

        # Boolean features
        booleans = x[:, 7:9].float()

        combined = torch.cat(
            embeddings + [booleans],
            dim=-1
        )

        return self.projection(combined)



class BondEncoder(nn.Module):
    def __init__(self, embedding_dim=32):
        super().__init__()

        self.bond_type = nn.Embedding(22, embedding_dim)
        self.stereo = nn.Embedding(6, embedding_dim)
        self.is_conjugated = nn.Embedding(2, embedding_dim)

        self.projection = nn.Linear(
            3 * embedding_dim,
            embedding_dim
        )

    def forward(self, edge_attr):
        embeddings = [
            self.bond_type(edge_attr[:, 0].long()),
            self.stereo(edge_attr[:, 1].long()),
            self.is_conjugated(edge_attr[:, 2].long()),
        ]

        combined = torch.cat(embeddings, dim=-1)
        return self.projection(combined)



class MoleculeEncoder(torch.nn.Module):

    def __init__(self, atom_embed_dim: int = 32, bond_embed_dim: int = 32):

        super().__init__()

        self.atom_encoder = AtomEncoder(atom_embed_dim)
        self.bond_encoder = BondEncoder(bond_embed_dim)
    
    def forward(self, graph):
        atom_embeddings = self.atom_encoder(graph.x)
        edge_embeddings = self.bond_encoder(graph.edge_attr)

        return torch_geometric.data.Data(
            x=atom_embeddings,
            edge_index=graph.edge_index,
            edge_attr=edge_embeddings,
            smiles=graph.smiles
        )
    
    def encode_dataset(self, loader, device=None, no_grad=False):
        """
        Encode a dataset using a PyG DataLoader.

        Yields one encoded Batch per loader iteration.
        """

        if device is None:
            device = next(self.parameters()).device

        self.eval() if no_grad else self.train()

        context = torch.no_grad() if no_grad else torch.enable_grad()

        with context:
            for graph_batch in loader:
                graph_batch = graph_batch.to(device)
                yield self.forward(graph_batch)