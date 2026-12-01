"""
Concept Taxonomy v1
===================

This taxonomy is used for manual annotation and evaluation of
Concept Discovery on the project's government-text dataset.

Important:
- Concepts are broad semantic domains.
- Concepts are NOT named entities.
- Multiple concepts may be assigned to one document.
- Avoid generic labels such as "Government", "India", "Development", etc.
"""

TAXONOMY_VERSION = "1.0"


CONCEPT_TAXONOMY = {
    "agriculture_rural_development": {
        "name": "Agriculture & Rural Development",
        "description": (
            "Agriculture, farming, farmers, agricultural schemes, "
            "rural livelihoods, rural development and allied activities."
        ),
        "include": [
            "farming and agriculture",
            "farmers and farmer welfare",
            "agricultural schemes",
            "rural development",
            "rural livelihoods",
            "agricultural training",
            "agri-related industries"
        ],
        "exclude": [
            "general food processing without agricultural focus",
            "urban development"
        ],
    },

    "healthcare_public_health": {
        "name": "Healthcare & Public Health",
        "description": (
            "Healthcare, disease prevention, public health, medical "
            "services, health awareness and rehabilitation."
        ),
        "include": [
            "healthcare",
            "public health",
            "disease prevention",
            "medical services",
            "health awareness",
            "rehabilitation",
            "TB prevention",
            "de-addiction"
        ],
        "exclude": [
            "general social welfare without health focus"
        ],
    },

    "education": {
        "name": "Education",
        "description": (
            "Schools, colleges, universities, students, scholarships, "
            "formal education and educational institutions."
        ),
        "include": [
            "schools",
            "colleges",
            "universities",
            "students",
            "scholarships",
            "higher education",
            "educational institutions",
            "academic programs"
        ],
        "exclude": [
            "vocational training when employment/skilling is the main focus"
        ],
    },

    "employment_skill_development": {
        "name": "Employment & Skill Development",
        "description": (
            "Employment generation, recruitment, vocational training, "
            "skill development, apprenticeships and employability."
        ),
        "include": [
            "employment",
            "jobs",
            "recruitment",
            "skill development",
            "vocational training",
            "ITI",
            "apprenticeships",
            "employability",
            "entrepreneurship when employment is central"
        ],
        "exclude": [
            "general education without employment or skill focus"
        ],
    },

    "social_welfare_inclusion": {
        "name": "Social Welfare & Inclusion",
        "description": (
            "Welfare and inclusion of vulnerable, disadvantaged or "
            "marginalized groups and social support programs."
        ),
        "include": [
            "social welfare",
            "disability inclusion",
            "support for vulnerable groups",
            "orphan support",
            "financial assistance",
            "social inclusion",
            "welfare access"
        ],
        "exclude": [
            "healthcare when health is the central topic",
            "education when education is the central topic"
        ],
    },

"economy_finance": {
    "name": "Economy & Finance",
    "description": (
        "Economic growth, finance, banking, insurance, financial "
        "protection, financial inclusion, trade-related economic "
        "activity and macroeconomic indicators."
    ),
    "include": [
        "GDP",
        "economic growth",
        "banking",
        "financial inclusion",
        "finance",
        "financial assistance",
        "economic policy",
        "trade when primarily economic",
        "insurance schemes",
        "accident insurance",
        "insurance premium",
        "accidental death and disability cover",
        "financial risk protection",
        "insurance coverage and claim benefits",
        "bank account linked insurance",
    ],
    "exclude": [
        "international relations when diplomacy is the main focus"
    ],
},


    "industry_manufacturing": {
        "name": "Industry & Manufacturing",
        "description": (
            "Industrial production, manufacturing, industrial ecosystems, "
            "sectoral industries and manufacturing infrastructure."
        ),
        "include": [
            "manufacturing",
            "industrial production",
            "industrial ecosystem",
            "semiconductor manufacturing",
            "industrial development",
            "sectoral industries"
        ],
        "exclude": [
            "general science research without industrial focus"
        ],
    },

    "infrastructure_transport": {
        "name": "Infrastructure & Transport",
        "description": (
            "Physical infrastructure, roads, highways, transport systems, "
            "connectivity and major infrastructure development."
        ),
        "include": [
            "roads",
            "highways",
            "transport",
            "railways",
            "infrastructure projects",
            "connectivity",
            "urban infrastructure"
        ],
        "exclude": [
            "housing as the primary topic"
        ],
    },

    "science_technology": {
        "name": "Science & Technology",
        "description": (
            "Scientific research, technological innovation, AI, advanced "
            "technology and research-driven development."
        ),
        "include": [
            "scientific research",
            "technology",
            "AI",
            "innovation",
            "research and development",
            "semiconductors",
            "advanced technology"
        ],
        "exclude": [
            "routine digital government services"
        ],
    },

    "digital_transformation": {
        "name": "Digital Transformation",
        "description": (
            "Digitalization of services, digital public infrastructure, "
            "digital identity, online systems and technology-enabled "
            "government/service delivery."
        ),
        "include": [
            "digitalization",
            "digital services",
            "digital infrastructure",
            "digital identity",
            "Aadhaar",
            "online government services",
            "digital public services"
        ],
        "exclude": [
            "scientific technology research without digital-service focus"
        ],
    },

    "environment_climate": {
        "name": "Environment & Climate",
        "description": (
            "Environmental protection, climate change, pollution control, "
            "conservation and ecological sustainability."
        ),
        "include": [
            "climate change",
            "environmental protection",
            "pollution",
            "ozone protection",
            "conservation",
            "biodiversity",
            "ecological sustainability"
        ],
        "exclude": [
            "energy topics unless environmental impact is central"
        ],
    },

    "energy": {
        "name": "Energy",
        "description": (
            "Energy production, distribution, fuels, electricity, gas, "
            "LPG and energy-related infrastructure or policy."
        ),
        "include": [
            "electricity",
            "LPG",
            "gas",
            "fuel",
            "energy production",
            "energy infrastructure",
            "energy efficiency",
            "renewable energy"
        ],
        "exclude": [
            "general environmental topics without energy focus"
        ],
    },

    "defence_security": {
        "name": "Defence & Security",
        "description": (
            "National defence, armed forces, military cooperation, "
            "defence infrastructure and security matters."
        ),
        "include": [
            "armed forces",
            "Army",
            "military",
            "defence",
            "military exercises",
            "defence infrastructure",
            "national security"
        ],
        "exclude": [
            "international relations when there is no defence/security focus"
        ],
    },

    "governance_public_administration": {
        "name": "Governance & Public Administration",
        "description": (
            "Government administration, public institutions, governance, "
            "elections, appointments and public service administration."
        ),
        "include": [
            "government administration",
            "public administration",
            "governance",
            "elections",
            "electoral administration",
            "government appointments",
            "public service delivery",
            "constitutional/public institutions"
        ],
        "exclude": [
            "generic references to government",
            "documents where another specific domain is clearly central"
        ],
    },

    "law_justice": {
        "name": "Law & Justice",
        "description": (
            "Courts, judicial administration, legal services, legal aid "
            "and access to justice."
        ),
        "include": [
            "courts",
            "judiciary",
            "judicial appointments",
            "legal services",
            "legal aid",
            "access to justice",
            "law and justice"
        ],
        "exclude": [
            "general governance without legal/justice focus"
        ],
    },

    "international_relations_diplomacy": {
        "name": "International Relations & Diplomacy",
        "description": (
            "Bilateral and multilateral relations, diplomatic visits, "
            "international agreements, summits and foreign cooperation."
        ),
        "include": [
            "bilateral relations",
            "diplomatic visits",
            "international agreements",
            "international summits",
            "foreign cooperation",
            "India-foreign country relations",
            "multilateral organizations"
        ],
        "exclude": [
            "domestic economic activity without international dimension"
        ],
    },

    "sports_youth_development": {
        "name": "Sports & Youth Development",
        "description": (
            "Sports, athletes, sporting events, youth development and "
            "youth-focused programs."
        ),
        "include": [
            "sports",
            "athletes",
            "sporting events",
            "Asian Games",
            "youth development",
            "youth programs",
            "youth leadership"
        ],
        "exclude": [
            "general education unless youth/sports is central"
        ],
    },

    "culture_heritage": {
        "name": "Culture & Heritage",
        "description": (
            "Cultural traditions, festivals, heritage, arts, literature, "
            "religious-cultural events and cultural identity."
        ),
        "include": [
            "festivals",
            "cultural traditions",
            "heritage",
            "arts",
            "literature",
            "cultural events",
            "religious-cultural celebrations",
            "cultural identity"
        ],
        "exclude": [
            "sports events",
            "purely administrative events"
        ],
    },

    "housing_basic_services": {
        "name": "Housing & Basic Services",
        "description": (
            "Housing, sanitation, drinking water and essential basic "
            "civic/public services."
        ),
        "include": [
            "housing",
            "housing schemes",
            "sanitation",
            "drinking water",
            "basic civic services",
            "essential public utilities"
        ],
        "exclude": [
            "large transport/infrastructure projects"
        ],
    },

    "tribal_development": {
        "name": "Tribal Development",
        "description": (
            "Development, welfare, empowerment and cultural preservation "
            "of tribal and indigenous communities."
        ),
        "include": [
            "tribal development",
            "tribal welfare",
            "tribal communities",
            "tribal empowerment",
            "tribal culture",
            "tribal education",
            "tribal livelihoods"
        ],
        "exclude": [
            "general social welfare with no tribal focus"
        ],
    },
}


def get_taxonomy():
    """Return the complete concept taxonomy."""
    return CONCEPT_TAXONOMY


def get_concept_names():
    """Return human-readable concept names."""
    return [
        concept["name"]
        for concept in CONCEPT_TAXONOMY.values()
    ]


def validate_taxonomy():
    """Validate basic taxonomy structure."""
    assert len(CONCEPT_TAXONOMY) == 20, (
        f"Expected 20 concepts, found {len(CONCEPT_TAXONOMY)}"
    )

    for concept_id, concept in CONCEPT_TAXONOMY.items():
        assert isinstance(concept_id, str)
        assert "name" in concept
        assert "description" in concept
        assert "include" in concept
        assert "exclude" in concept

        assert isinstance(concept["name"], str)
        assert isinstance(concept["description"], str)
        assert isinstance(concept["include"], list)
        assert isinstance(concept["exclude"], list)

    return True


if __name__ == "__main__":
    validate_taxonomy()

    print(f"Taxonomy version : {TAXONOMY_VERSION}")
    print(f"Total concepts   : {len(CONCEPT_TAXONOMY)}")
    print("\nConcepts:")

    for index, concept in enumerate(CONCEPT_TAXONOMY.values(), start=1):
        print(f"{index:02d}. {concept['name']}")

    print("\nTaxonomy validation: PASSED")