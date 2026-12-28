import re
from typing import Any

OFFICIAL_SOURCES: list[dict[str, Any]] = [
    {
        "id": "sama_money",
        "name": "SAMA Money — Site officiel",
        "type": "Paiement mobile",
        "url": "https://sama.money/",
        "note": "Vérifier les services, tarifs et alertes de sécurité officiels SAMA Money.",
        "keywords": ["sama", "sama money", "cenou", "bourse étudiante", "#600#"],
    },
    {
        "id": "sama_etudiants",
        "name": "SAMA Money — Espace Étudiants / Bourses",
        "type": "Paiement mobile",
        "url": "https://sama.money/etudiants/",
        "note": "Informations officielles sur le versement et le retrait des bourses.",
        "keywords": ["bourse", "cenou", "étudiant", "boursier"],
    },
    {
        "id": "orange_mali",
        "name": "Orange Mali — Site officiel",
        "type": "Opérateur officiel",
        "url": "https://www.orangemali.com/fr/accueil.html",
        "note": "Offres, communiqués et portail officiel Orange Mali.",
        "keywords": ["orange", "orange mali", "orange money"],
    },
    {
        "id": "moov_mali",
        "name": "Moov Africa Malitel — Site officiel",
        "type": "Opérateur officiel",
        "url": "https://www.moov-africa.ml/",
        "note": "Offres et informations officielles Moov Africa Malitel.",
        "keywords": ["moov", "malitel", "moov africa", "moov money"],
    },
    {
        "id": "sgg_mali",
        "name": "SGG Mali — Secrétariat Général du Gouvernement",
        "type": "Institution publique",
        "url": "https://sgg-mali.ml/",
        "note": "Communiqués du Conseil des Ministres, décrets et textes officiels.",
        "keywords": ["gouvernement", "conseil des ministres", "décret", "ministère", "sgg", "journal officiel"],
    },
    {
        "id": "administration_mali",
        "name": "Administration Malienne — Démarches administratives",
        "type": "Portail officiel",
        "url": "https://demarchesadministratives.gouv.ml/",
        "note": "Portail administratif officiel de l'État.",
        "keywords": ["administration", "carte d'identité", "passeport", "démarche", "gouv.ml", "état civil"],
    },
    {
        "id": "justice_mali",
        "name": "Ministère de la Justice et des Droits de l'Homme",
        "type": "Ministère / Justice",
        "url": "https://www.justice.gouv.ml/",
        "note": "Communiqués judiciaires, textes légaux et informations officielles de la justice.",
        "keywords": ["justice", "tribunal", "procureur", "magistrat", "arrêté", "loi", "droits de l'homme", "prison"],
    },
    {
        "id": "sante_mali",
        "name": "Ministère de la Santé et du Développement Social",
        "type": "Ministère / Santé",
        "url": "https://www.sante.gov.ml/",
        "note": "Alertes sanitaires, campagnes de vaccination et communiqués officiels de santé.",
        "keywords": ["santé", "hôpital", "épidémie", "vaccin", "vaccination", "maladie", "chu", "centre de santé", "msds"],
    },
    {
        "id": "education_mali",
        "name": "Ministère de l'Éducation Nationale",
        "type": "Ministère / Éducation",
        "url": "https://www.education.gov.ml/",
        "note": "Calendriers scolaires, examens officiels (DEF, BAC, CAP) et notes ministérielles.",
        "keywords": ["éducation", "école", "examens", "bac", "def", "rentrée scolaire", "enseignant", "académie"],
    },
    {
        "id": "emploi_anpe_mali",
        "name": "ANPE Mali — Agence Nationale Pour l'Emploi",
        "type": "Emploi / Insertion",
        "url": "https://www.anpe-mali.org/",
        "note": "Offres d'emploi, concours, stages et dispositifs officiels d'insertion professionnelle.",
        "keywords": ["emploi", "recrutement", "concours", "stage", "anpe", "travail", "embauche", "formation"],
    },
    {
        "id": "energie_edm_mali",
        "name": "EDM-SA — Énergie du Mali",
        "type": "Énergie / Service public",
        "url": "https://www.edm.ml/",
        "note": "Communiqués sur la fourniture d'électricité, délestages, facturation et agences EDM.",
        "keywords": ["edm", "énergie du mali", "électricité", "délestage", "courant", "facture", "compteur", "ischia"],
    },
    {
        "id": "finances_mali",
        "name": "Ministère de l'Économie et des Finances",
        "type": "Ministère / Finances",
        "url": "https://www.finances.gov.ml/",
        "note": "Lois de finances, taxes, douanes, marchés publics et communiqués économiques.",
        "keywords": ["finances", "budget", "impôt", "douane", "taxe", "trésor", "économie", "marché public"],
    },
    {
        "id": "securite_mali",
        "name": "Ministère de la Sécurité et de la Protection Civile",
        "type": "Ministère / Sécurité",
        "url": "https://www.securite.gov.ml/",
        "note": "Avis de sécurité, protection civile, consignes d'urgence et communiqués officiels.",
        "keywords": ["sécurité", "police", "gendarmerie", "protection civile", "alerte", "urgence", "inondation"],
    },
]


def contains_keyword(text: str, keyword: str) -> bool:
    """Cherche le mot-clé en mot entier (pluriel en « s » accepté)."""
    pattern = rf"(?<!\w){re.escape(keyword)}s?(?!\w)"
    return re.search(pattern, text) is not None


def match_official_sources(text: str, limit: int = 4) -> list[dict[str, str]]:
    normalized = (text or "").lower()
    if not normalized.strip():
        return []

    matched: list[dict[str, str]] = []
    for source in OFFICIAL_SOURCES:
        if any(contains_keyword(normalized, kw) for kw in source["keywords"]):
            matched.append(
                {
                    "name": source["name"],
                    "type": source["type"],
                    "url": source["url"],
                    "note": source["note"],
                }
            )
        if len(matched) >= limit:
            break

    return matched


def format_sources_for_prompt(sources: list[dict[str, str]]) -> str:
    if not sources:
        return "Aucune source prédéfinie détectée par mot-clé ; privilégiez les sites officiels (.gouv.ml, institutions publiques, opérateurs officiels)."

    lines = ["Sources officielles prioritaires détectées pour ce sujet :"]
    for src in sources:
        lines.append(f"- {src['name']} ({src['type']}) : {src['url']} — {src['note']}")
    return "\n".join(lines)
