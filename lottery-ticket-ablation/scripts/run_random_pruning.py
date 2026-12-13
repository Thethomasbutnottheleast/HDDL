%%writefile scripts/run_random_pruning.py
import os
import argparse
import torch
import yaml

# Nous importons les modules du projet pour garder exactement le même protocole d'entraînement
from src.models import get_model
from src.data import get_dataloaders
from src.trainer import TrainConfig, train
from src.utils import set_seed

def generate_random_mask(original_mask):
    random_mask = {}
    for name, tensor in original_mask.items():
        num_elements = tensor.numel()
        num_ones = int(tensor.sum().item())
        flat_tensor = torch.zeros(num_elements, dtype=tensor.dtype, device=tensor.device)
        indices = torch.randperm(num_elements)[:num_ones]
        flat_tensor[indices] = 1.0
        random_mask[name] = flat_tensor.view(tensor.shape)
    return random_mask

def main():
    parser = argparse.ArgumentParser(description="CLI pour tester le Random Pruning")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers le fichier de config YAML")
    parser.add_argument("--seed", type=int, default=0, help="Graine aléatoire")
    parser.add_argument("--round", type=int, required=True, help="Le round d'élagage (ex: 1, 2, 3) pour copier la densité")
    parser.add_argument("--lr", type=float, default=None, help="Surcharger le learning rate (optionnel)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda/cpu)")
    args = parser.parse_args()

    set_seed(args.seed)

    # Charger la configuration du projet
    with open(args.config, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    model_name = config_dict["model"]
    dataset_name = config_dict["dataset"]
    
    # Déterminer les chemins de fichiers de référence
    config_name = os.path.basename(args.config).replace(".yaml", "")
    original_mask_path = f"runs/{config_name}/seed{args.seed}/mask_r{args.round:02d}.pt"
    
    if not os.path.exists(original_mask_path):
        print(f"[Erreur] Le masque IMP de référence n'existe pas : {original_mask_path}")
        print("Veuillez d'abord exécuter l'IMP pour ce round.")
        return

    print(f"[Random Pruning] Chargement du masque de référence pour densité : {original_mask_path}")
    original_mask = torch.load(original_mask_path, map_location=args.device)
    
    # Générer le masque aléatoire équivalent
    random_mask = generate_random_mask(original_mask)
    
    # Instancier le modèle et appliquer les poids initiaux (provenant du round 0 / dense)
    model = get_model(model_name, dataset_name).to(args.device)
    initial_weights_path = f"runs/{config_name}/seed{args.seed}/weights_r00.pt"
    
    if os.path.exists(initial_weights_path):
        model.load_state_dict(torch.load(initial_weights_path, map_location=args.device))
        print("[Random Pruning] Initialisation avec les poids initiaux d'origine.")
    else:
        print("[Random Pruning] Attention : Aucun poids initial trouvé à l'état r00, utilisation de l'init courante.")

    # Préparer les données
    train_loader, val_loader, test_loader = get_dataloaders(dataset_name, batch_size=config_dict.get("batch_size", 128))
    
    # Configuration de l'entraînement
    lr = args.lr if args.lr is not None else config_dict.get("lr", 0.1)
    train_config = TrainConfig(
        epochs=config_dict.get("epochs", 100),
        lr=lr,
        weight_decay=config_dict.get("weight_decay", 1e-4),
        warmup_epochs=config_dict.get("warmup", 0),
        device=args.device
    )

    print(f"[Random Pruning] Début de l'entraînement pour le round {args.round} avec lr={lr}...")
    
    # Entraîner le modèle avec le masque de random pruning
    test_acc, results_history = train(model, train_loader, val_loader, test_loader, train_config, mask=random_mask)
    
    print(f"[Random Pruning] Terminé ! Test Accuracy final : {test_acc:.4f}")

if __name__ == "__main__":
    main()