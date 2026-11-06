import torch
import torch.nn as nn
import torch.nn.functional as F

class UserTower(nn.Module):
    def __init__(self, num_users, num_genders, num_age_groups, num_occ_groups,
                 emb_dim=64, hidden_dim=128, out_dim=128):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.gender_emb = nn.Embedding(num_genders, 8)
        self.age_emb = nn.Embedding(num_age_groups, 16)
        self.occ_emb = nn.Embedding(num_occ_groups, 16)

        concat_dim = emb_dim + 8 + 16 + 16
        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, u_idx, gender, age, occ):
        u = self.user_emb(u_idx)
        g = self.gender_emb(gender)
        a = self.age_emb(age)
        o = self.occ_emb(occ)

        x = torch.cat([u, g, a, o], dim=-1)
        x = self.mlp(x)
        return F.normalize(x, p=2, dim=-1)


class ItemTower(nn.Module):
    def __init__(self, num_items, num_genres, text_emb_dim=384,
                 emb_dim=64, hidden_dim=128, out_dim=128):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.genre_proj = nn.Linear(num_genres, 16)
        self.text_proj = nn.Linear(text_emb_dim, 32)

        concat_dim = emb_dim + 16 + 32
        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, i_idx, genres, title_embs):
        i = self.item_emb(i_idx)
        g = F.relu(self.genre_proj(genres))
        t = F.relu(self.text_proj(title_embs))

        x = torch.cat([i, g, t], dim=-1)
        x = self.mlp(x)
        return F.normalize(x, p=2, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_genders, num_age_groups, num_occ_groups,
                 num_items, num_genres, out_dim=128, temperature=0.05):
        super().__init__()
        self.user_tower = UserTower(num_users, num_genders, num_age_groups, num_occ_groups, out_dim=out_dim)
        self.item_tower = ItemTower(num_items, num_genres, out_dim=out_dim)
        self.temperature = temperature

    def forward(self, user_features, item_features):
        user_embs = self.user_tower(*user_features)
        item_embs = self.item_tower(*item_features)
        return user_embs, item_embs