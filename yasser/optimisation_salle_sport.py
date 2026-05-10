"""
=============================================================================
 OPTIMISATION D'UN PARC D'ÉQUIPEMENTS SPORTIFS
 Résolution par Programmation Linéaire — Python
=============================================================================
 Auteurs : Yassir Haigoun, Hamza Kahli, Mohamed Reda Sakh Khane
 Encadrants : Abdelati REHA & Yassine SAFSOUF
 Année Universitaire : 2025-2026
=============================================================================
 Bibliothèques requises :
   pip install scipy numpy matplotlib
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.optimize import linprog

# ---------------------------------------------------------------------------
# PARAMÈTRES GÉNÉRAUX DE LA SALLE
# ---------------------------------------------------------------------------
MACHINES = {
    "Full Body":  4,
    "Biceps":     2,
    "Triceps":    2,
    "Legs":       4,
    "Dorsaux":    4,
    "Cardio":     4,
}
DUREE_POINTE = 60  # minutes

def capacite(nb_machines):
    """Capacité totale d'un atelier sur la fenêtre de pointe (en minutes)."""
    return nb_machines * DUREE_POINTE


# ===========================================================================
# CHAPITRE 1 — MODÈLE À 2 VARIABLES — MÉTHODE GRAPHIQUE
# ===========================================================================
# Variables :
#   x = nb d'adhérents Profil 1 "Haut du corps & Cardio"
#   y = nb d'adhérents Profil 2 "Bas du corps & Full Body"
#
# Utilisation :
#   Profil x : Biceps 15 min, Triceps 15 min, Cardio 20 min
#   Profil y : Legs 20 min, Full Body 20 min, Cardio 15 min
#
# max Z = x + y
# Contraintes :
#   15x ≤ 120   (Biceps)
#   15x ≤ 120   (Triceps — idem, redondante)
#   20y ≤ 240   (Legs)
#   20y ≤ 240   (Full Body — idem, redondante)
#   20x + 15y ≤ 240  (Cardio partagé)
#   x, y ≥ 0
# ===========================================================================

def resoudre_chapitre1():
    print("\n" + "="*60)
    print("  CHAPITRE 1 — RÉSOLUTION PAR MÉTHODE GRAPHIQUE (2 VAR.)")
    print("="*60)

    # --- Résolution via linprog (SciPy minimise → on négative l'objectif)
    c = [-1, -1]  # -Z car linprog minimise

    A_ub = [
        [15,  0],   # Biceps
        [ 0, 20],   # Legs
        [20, 15],   # Cardio (partagé)
    ]
    b_ub = [
        capacite(MACHINES["Biceps"]),    # 120
        capacite(MACHINES["Legs"]),      # 240
        capacite(MACHINES["Cardio"]),    # 240
    ]

    bounds = [(0, None), (0, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    if res.success:
        x_opt, y_opt = res.x
        Z_opt = -res.fun
        print(f"\n  ✅ Solution optimale trouvée :")
        print(f"     x* (Profil 'Haut du corps & Cardio') = {x_opt:.4f} ≈ {round(x_opt)} adhérents")
        print(f"     y* (Profil 'Bas du corps & Full Body') = {y_opt:.4f} ≈ {round(y_opt)} adhérents")
        print(f"     Z* (Total adhérents) = {Z_opt:.4f} ≈ {round(Z_opt)} adhérents")
        print()
        print("  Vérification des contraintes :")
        print(f"     Biceps  : 15×{x_opt:.1f} = {15*x_opt:.1f} ≤ {b_ub[0]} ✓")
        print(f"     Legs    : 20×{y_opt:.1f} = {20*y_opt:.1f} ≤ {b_ub[1]} ✓")
        print(f"     Cardio  : 20×{x_opt:.1f} + 15×{y_opt:.1f} = {20*x_opt+15*y_opt:.1f} ≤ {b_ub[2]} ✓")
    else:
        print("  ❌ Aucune solution trouvée.")
        return

    # --- Tracé de la région réalisable
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.linspace(0, 15, 400)

    # Droites frontières des contraintes
    y_biceps  = np.full_like(x, b_ub[0] / 15)                # x = 8
    y_legs    = np.full_like(x, b_ub[1] / 20)                 # y = 12
    y_cardio  = (b_ub[2] - 20 * x) / 15                       # 20x + 15y = 240

    ax.plot(x, y_biceps,  label="Biceps : 15x = 120  →  x = 8", color='steelblue',  lw=2)
    ax.plot(x, y_legs,    label="Legs   : 20y = 240  →  y = 12", color='darkorange', lw=2)
    ax.plot(x, y_cardio,  label="Cardio : 20x + 15y = 240",        color='green',      lw=2)

    # Remplissage de la région réalisable
    y_feasible = np.minimum.reduce([
        y_biceps,
        y_legs,
        np.maximum(y_cardio, 0),
    ])
    y_feasible = np.clip(y_feasible, 0, None)
    ax.fill_between(x, 0, y_feasible, alpha=0.15, color='purple', label="Région réalisable")

    # Sommets (points d'intersection)
    vertices = [
        (0, 0),
        (8, 0),
        (8, 80/15),       # Intersection Biceps & Cardio : x=8, y=(240-160)/15
        (0, 12),
    ]
    for (vx, vy) in vertices:
        z_v = vx + vy
        ax.scatter(vx, vy, color='purple', zorder=5, s=60)
        ax.annotate(f"({vx:.1f}, {vy:.1f})\nZ={z_v:.2f}",
                    xy=(vx, vy), xytext=(vx + 0.3, vy + 0.3), fontsize=8, color='purple')

    # Point optimal
    ax.scatter(x_opt, y_opt, color='red', zorder=6, s=100, label=f"Optimal : ({x_opt:.1f}, {y_opt:.1f}) — Z={Z_opt:.2f}")
    ax.annotate(f"OPTIMAL\n({x_opt:.1f}, {y_opt:.1f})\nZ = {Z_opt:.2f}",
                xy=(x_opt, y_opt), xytext=(x_opt + 0.5, y_opt - 1.5),
                fontsize=9, color='red', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='red'))

    ax.set_xlabel("x — Profil 'Haut du corps & Cardio'", fontsize=11)
    ax.set_ylabel("y — Profil 'Bas du corps & Full Body'", fontsize=11)
    ax.set_title("Chapitre 1 — Région réalisable et point optimal\n(Méthode graphique)", fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 16)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("chapitre1_graphique.png", dpi=150, bbox_inches='tight')
    print("\n  📊 Graphique sauvegardé : chapitre1_graphique.png")
    plt.show()


# ===========================================================================
# CHAPITRE 2 — MODÈLE À 3 VARIABLES — MÉTHODE SIMPLEXE
# ===========================================================================
# Variables :
#   x = nb d'adhérents Profil "Haut du corps"
#   y = nb d'adhérents Profil "Bas du corps & Full Body"
#   z = nb d'adhérents Profil "Dos & Cardio"
#
# Utilisation :
#   Profil x : Biceps 15 min, Triceps 15 min, Cardio 20 min
#   Profil y : Legs 20 min, Full Body 20 min, Cardio 15 min
#   Profil z : Dorsaux 20 min, Cardio 10 min
#
# max Z = x + y + z
# Contraintes :
#   15x          ≤ 120   (Biceps)
#   15x          ≤ 120   (Triceps — idem)
#        20y     ≤ 240   (Legs)
#        20y     ≤ 240   (Full Body — idem)
#             20z ≤ 240  (Dorsaux)
#   20x + 15y + 10z ≤ 240  (Cardio partagé)
#   x, y, z ≥ 0
# ===========================================================================

def resoudre_chapitre2():
    print("\n" + "="*60)
    print("  CHAPITRE 2 — RÉSOLUTION PAR MÉTHODE SIMPLEXE (3 VAR.)")
    print("="*60)

    c = [-1, -1, -1]  # linprog minimise → on négative l'objectif

    A_ub = [
        [15,  0,  0],   # Biceps
        [ 0, 20,  0],   # Legs
        [ 0,  0, 20],   # Dorsaux
        [20, 15, 10],   # Cardio (partagé)
    ]
    b_ub = [
        capacite(MACHINES["Biceps"]),    # 120
        capacite(MACHINES["Legs"]),      # 240
        capacite(MACHINES["Dorsaux"]),   # 240
        capacite(MACHINES["Cardio"]),    # 240
    ]

    bounds = [(0, None), (0, None), (0, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    if res.success:
        x_opt, y_opt, z_opt = res.x
        Z_opt = -res.fun
        print(f"\n  ✅ Solution optimale trouvée :")
        print(f"     x* (Profil 'Haut du corps')           = {x_opt:.4f} ≈ {round(x_opt)} adhérents")
        print(f"     y* (Profil 'Bas du corps & Full Body') = {y_opt:.4f} ≈ {round(y_opt)} adhérents")
        print(f"     z* (Profil 'Dos & Cardio')             = {z_opt:.4f} ≈ {round(z_opt)} adhérents")
        print(f"     Z* (Total adhérents)                   = {Z_opt:.4f} ≈ {round(Z_opt)} adhérents")
        print()
        print("  Utilisation des ateliers à la solution optimale :")

        utilisation = {
            "Biceps":   15 * x_opt,
            "Legs":     20 * y_opt,
            "Dorsaux":  20 * z_opt,
            "Cardio":   20 * x_opt + 15 * y_opt + 10 * z_opt,
        }
        capacites = {
            "Biceps":  b_ub[0],
            "Legs":    b_ub[1],
            "Dorsaux": b_ub[2],
            "Cardio":  b_ub[3],
        }
        for atelier, util in utilisation.items():
            cap = capacites[atelier]
            pct = util / cap * 100
            sature = "🔴 SATURÉ" if abs(util - cap) < 0.01 else "🟢"
            print(f"     {atelier:<10}: {util:6.1f} / {cap} min  ({pct:5.1f}%)  {sature}")
    else:
        print("  ❌ Aucune solution trouvée.")
        return

    # --- Diagramme en barres : utilisation vs capacité
    ateliers = list(utilisation.keys())
    utils    = [utilisation[a] for a in ateliers]
    caps     = [capacites[a]   for a in ateliers]
    pcts     = [u / c * 100 for u, c in zip(utils, caps)]

    x_pos = np.arange(len(ateliers))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Sous-graphe 1 : minutes utilisées vs capacité
    bars_cap  = ax1.bar(x_pos - width/2, caps,  width, label="Capacité disponible", color='lightsteelblue', edgecolor='navy')
    bars_util = ax1.bar(x_pos + width/2, utils, width, label="Utilisation réelle",   color='tomato',         edgecolor='darkred')

    for bar, val in zip(bars_util, utils):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                 f"{val:.0f}", ha='center', va='bottom', fontsize=9, fontweight='bold', color='darkred')

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ateliers, fontsize=10)
    ax1.set_ylabel("Minutes utilisées", fontsize=11)
    ax1.set_title("Utilisation vs Capacité des ateliers\n(solution optimale Chapitre 2)", fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, max(caps) * 1.15)
    ax1.grid(axis='y', linestyle='--', alpha=0.5)

    # Sous-graphe 2 : taux d'utilisation (%)
    couleurs = ['tomato' if p >= 99.9 else 'steelblue' for p in pcts]
    bars_pct = ax2.bar(ateliers, pcts, color=couleurs, edgecolor='navy')
    ax2.axhline(y=100, color='red', linestyle='--', lw=1.5, label="Saturation (100%)")

    for bar, pct in zip(bars_pct, pcts):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 f"{pct:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

    sature_patch = mpatch
    es.Patch(color='tomato',    label='Atelier saturé (goulot)')
    libre_patch  = mpatches.Patch(color='steelblue', label='Atelier disponible')
    ax2.legend(handles=[sature_patch, libre_patch], fontsize=9)
    ax2.set_ylabel("Taux d'utilisation (%)", fontsize=11)
    ax2.set_title("Taux d'utilisation des ateliers\n(identification des goulots d'étranglement)", fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 115)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)

    plt.suptitle(f"Chapitre 2 — Solution optimale : x={round(x_opt)}, y={round(y_opt)}, z={round(z_opt)}, Z={round(Z_opt)}",
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig("chapitre2_simplexe.png", dpi=150, bbox_inches='tight')
    print("\n  📊 Graphique sauvegardé : chapitre2_simplexe.png")
    plt.show()


# ===========================================================================
# MENU PRINCIPAL
# ===========================================================================

def afficher_entete():
    print("\n" + "="*60)
    print("   OPTIMISATION D'UN PARC D'ÉQUIPEMENTS SPORTIFS")
    print("   Programmation Linéaire & Python")
    print("   3ème année — Ingénierie Informatique et Réseaux")
    print("="*60)
    print("\n  Salle de sport : 20 machines réparties en 6 ateliers")
    print("  Fenêtre de pointe : 60 minutes\n")
    for atelier, nb in MACHINES.items():
        print(f"    • {atelier:<12} : {nb} machines  ({capacite(nb)} min disponibles)")

def menu():
    afficher_entete()
    print("\n" + "-"*60)
    print("  MENU PRINCIPAL")
    print("-"*60)
    print("  [1]  Chapitre 1 — Méthode graphique  (2 variables)")
    print("  [2]  Chapitre 2 — Méthode Simplexe   (3 variables)")
    print("  [3]  Exécuter les deux chapitres")
    print("  [0]  Quitter")
    print("-"*60)

    while True:
        choix = input("\n  Votre choix : ").strip()
        if choix == "1":
            resoudre_chapitre1()
        elif choix == "2":
            resoudre_chapitre2()
        elif choix == "3":
            resoudre_chapitre1()
            resoudre_chapitre2()
        elif choix == "0":
            print("\n  Au revoir !\n")
            break
        else:
            print("  Choix invalide. Entrez 0, 1, 2 ou 3.")

        menu()
        break  # Quitter après exécution si lancé une seule fois


if __name__ == "__main__":
    menu()
