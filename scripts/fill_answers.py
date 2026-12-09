"""Ask, once, every answer the application forms may need, and keep them in AIHawk's store.

Run from the AIHawk folder, with AIHawk closed:

    uv run --no-project --with . python scripts/fill_answers.py

Each question shows the answer kept already, or a suggestion: Enter keeps it, text replaces it, a single "-" removes it.
The answers go to data/jobs.db, the same place as e, Your answers; the form-filling model reads them with the CV.
"""

from __future__ import annotations

import sys

from aihawk.config import default_home, load_config
from aihawk.store import Store

# (name the model reads, the question asked, the suggestion when nothing is kept yet). Names are plain English words: the
# model reads "name: value" lines. A suggestion of "" means there is nothing sensible to suggest: only the person knows.
QUESTIONS: list[tuple[str, str, str]] = [
    # Who
    ("first_name", "Prénom", ""),
    ("last_name", "Nom de famille", ""),
    ("email", "Adresse e-mail pour les candidatures", ""),
    ("phone", "Téléphone, avec l'indicatif (ex. +33 6 12 34 56 78)", ""),
    ("linkedin", "Lien de votre profil LinkedIn", ""),
    ("website", "Site web, GitHub ou portfolio (vide si aucun)", ""),
    # Where
    ("address", "Adresse postale (rue et numéro)", ""),
    ("postal_code", "Code postal", ""),
    ("location", "Ville et pays où vous habitez (ex. Paris, France)", ""),
    ("nationality", "Nationalité", ""),
    ("work_authorization", "Droit de travailler", "Autorisé(e) à travailler en France et dans l'Union européenne (dont Luxembourg, Belgique, Pays-Bas) sans visa. Pour le Canada : nécessite un permis de travail."),
    ("visa_sponsorship_needed", "Besoin d'un parrainage de visa ?", "Non pour l'Union européenne ; oui pour le Canada"),
    ("relocation", "Prêt(e) à déménager ?", "Oui, vers le Luxembourg, la Belgique, les Pays-Bas, le Canada ou ailleurs en France"),
    ("remote", "Préférence de travail", "Hybride ou sur site ; ouvert(e) au télétravail"),
    ("travel", "Déplacements professionnels acceptés ?", "Oui, occasionnels"),
    ("driving_licence", "Permis de conduire", "Permis B"),
    # The job wanted
    ("contract_type", "Type de contrat recherché", "CDI de préférence, CDD accepté. Pas de stage, pas d'alternance, pas de freelance."),
    ("salary_expectation", "Prétention salariale (brut annuel)", "Selon le poste et la grille de l'entreprise ; ouvert(e) à la discussion"),
    ("current_salary", "Salaire actuel (vide pour ne pas le donner)", ""),
    ("notice_period", "Préavis", "1 mois"),
    ("availability", "Date de disponibilité", "Dès que possible, selon le préavis"),
    ("current_company", "Entreprise actuelle (vide si aucune)", ""),
    ("current_title", "Poste actuel", ""),
    ("years_of_experience", "Années d'expérience professionnelle", ""),
    ("highest_degree", "Diplôme le plus élevé (ex. Master Finance quantitative, 2025, Université X)", ""),
    ("languages", "Langues et niveaux", "Français : langue maternelle ; Anglais : courant (C1)"),
    ("skills_summary", "Compétences clés en une ligne", ""),
    # Form questions that come back often
    ("how_did_you_hear", "Comment avez-vous connu l'offre ?", "Site carrière de l'entreprise"),
    ("why_this_company", "Pourquoi cette entreprise ? (consigne pour l'IA)", "Écrire 2 ou 3 phrases précises à partir de l'offre et de mon CV : le métier, l'équipe, les enjeux du poste."),
    ("cover_letter", "Lettre de motivation (consigne pour l'IA)", "Si demandée : courte (150 mots maximum), en français ou dans la langue de l'offre, sobre, à partir de mon CV et de l'offre, sans inventer d'expérience."),
    ("references", "Références", "Disponibles sur demande"),
    ("over_18", "Avez-vous plus de 18 ans ?", "Oui"),
    ("criminal_record", "Casier judiciaire", "Vierge"),
    ("previously_worked_here", "Avez-vous déjà travaillé pour cette entreprise ?", "Non"),
    ("relatives_at_company", "Proches travaillant dans l'entreprise ?", "Non"),
    ("non_compete", "Clause de non-concurrence en cours ?", "Non"),
    ("background_check", "Accepte une vérification des antécédents ?", "Oui"),
    ("gender", "Genre (questionnaires facultatifs)", "Je préfère ne pas répondre"),
    ("ethnicity", "Origine (questionnaires facultatifs)", "Je préfère ne pas répondre"),
    ("disability", "Handicap / RQTH (questionnaires facultatifs)", "Je préfère ne pas répondre"),
    ("veteran_status", "Statut d'ancien combattant (formulaires américains/canadiens)", "Non"),
    ("pronouns", "Pronoms", "Je préfère ne pas répondre"),
    ("marketing_consent", "Accepter de recevoir des offres de l'entreprise ?", "Oui"),
    ("talent_pool", "Accepter que le CV soit gardé pour d'autres postes ?", "Oui"),
]


def main() -> None:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    config = load_config(default_home())
    store = Store(config.store_file)
    kept = store.answers()
    print("Pour chaque question : Entrée garde la réponse entre [ ], du texte la remplace, un seul - la supprime.\n")
    changed = 0
    try:
        for name, question, suggestion in QUESTIONS:
            current = kept.get(name, "") or suggestion
            shown = f" [{current}]" if current else ""
            typed = input(f"{question}{shown}\n> ").strip()
            value = "" if typed == "-" else (typed or current)
            if value != kept.get(name, ""):
                store.set_answer(name, value)
                changed += 1
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nArrêté : les réponses déjà données sont gardées.")
    finally:
        store.close()
    print(f"Terminé : {changed} réponse(s) enregistrée(s). Elles sont dans AIHawk, touche e puis Your answers.")


if __name__ == "__main__":
    main()
