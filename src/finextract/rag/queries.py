# v0 - one English query per metric; relies on bge-m3 cross-lingual carry to
# the FI/SE/NO pages. Retained for the docs/retrieval_results.md comparison.
METRIC_QUERIES: dict[str, str] = {
    "revenue":              "consolidated income statement revenue net sales turnover",
    "operating_profit":     "consolidated income statement operating profit EBIT operating income",
    "profit_before_tax":    "consolidated income statement profit before tax pre-tax income",
    "profit_for_period":    "consolidated income statement profit for the period net profit net income",
    "total_assets":         "consolidated balance sheet total assets statement of financial position",
    "total_equity":         "consolidated balance sheet total equity shareholders equity",
    "cash_and_equivalents": "consolidated balance sheet cash and cash equivalents",
    "cash_flow_operating":  "consolidated cash flow statement net cash from operating activities",
    "cash_flow_investing":  "consolidated cash flow statement net cash from investing activities",
    "cash_flow_financing":  "consolidated cash flow statement net cash from financing activities",
}


# v1 - one shared query per language across all 10 metrics; failed the bar
# (balance-sheet starvation from the averaged embedding). Retained as reference.
LANG_QUERIES: dict[str, str] = {
    "eng": (
        "consolidated income statement balance sheet cash flow statement "
        "revenue net sales operating profit EBIT EBITDA profit before tax "
        "profit for the period total assets total equity cash and cash equivalents "
        "net cash from operating investing financing activities"
    ),
    "fin": (
        "konsernin tuloslaskelma tase rahavirtalaskelma "
        "liikevaihto liiketulos liikevoitto tulos ennen veroja tilikauden tulos "
        "varat oma pääoma rahavarat "
        "liiketoiminnan investointien rahoituksen rahavirta"
    ),
    "swe": (
        "koncernens resultaträkning balansräkning kassaflödesanalys "
        "nettoomsättning rörelseresultat resultat före skatt periodens resultat "
        "tillgångar eget kapital likvida medel "
        "den löpande verksamheten investeringsverksamheten finansieringsverksamheten"
    ),
    "nor": (
        "konsernets resultatregnskap balanse kontantstrømoppstilling "
        "driftsinntekter driftsresultat resultat før skatt årets resultat "
        "eiendeler egenkapital kontanter og kontantekvivalenter "
        "driftsaktiviteter investeringsaktiviteter finansieringsaktiviteter"
    ),
}


# v2 - one query per (language, statement); each metric reads its statement
# query via METRIC_TO_STATEMENT. Retained as reference.
STATEMENT_QUERIES: dict[str, dict[str, str]] = {
    "eng": {
        "income":   "consolidated income statement revenue net sales operating profit EBIT EBITDA profit before tax profit for the period net profit",
        "balance":  "consolidated balance sheet statement of financial position total assets total equity shareholders equity cash and cash equivalents current non-current",
        "cashflow": "consolidated cash flow statement net cash from operating activities investing activities financing activities",
    },
    "fin": {
        "income":   "konsernin tuloslaskelma liikevaihto liiketulos liikevoitto tulos ennen veroja tilikauden tulos",
        "balance":  "konsernin tase varat oma pääoma rahavarat lyhytaikaiset pitkäaikaiset",
        "cashflow": "konsernin rahavirtalaskelma liiketoiminnan rahavirta investointien rahavirta rahoituksen rahavirta",
    },
    "swe": {
        "income":   "koncernens resultaträkning nettoomsättning rörelseresultat resultat före skatt periodens resultat",
        "balance":  "koncernens balansräkning tillgångar eget kapital likvida medel kortfristiga långfristiga",
        "cashflow": "koncernens kassaflödesanalys kassaflöde från den löpande verksamheten investeringsverksamheten finansieringsverksamheten",
    },
    "nor": {
        "income":   "konsernets resultatregnskap driftsinntekter driftsresultat resultat før skatt årets resultat",
        "balance":  "konsernets balanse eiendeler egenkapital kontanter og kontantekvivalenter kortsiktige langsiktige",
        "cashflow": "konsernets kontantstrømoppstilling kontantstrøm fra driftsaktiviteter investeringsaktiviteter finansieringsaktiviteter",
    },
}


# (v2) metric -> statement mapping.
METRIC_TO_STATEMENT: dict[str, str] = {
    "revenue":              "income",
    "operating_profit":     "income",
    "profit_before_tax":    "income",
    "profit_for_period":    "income",
    "total_assets":         "balance",
    "total_equity":         "balance",
    "cash_and_equivalents": "balance",
    "cash_flow_operating":  "cashflow",
    "cash_flow_investing":  "cashflow",
    "cash_flow_financing":  "cashflow",
}


# v3 - per-(language, metric) query: native statement anchor + native line-item
# label + synonyms + the English term (preserves bge-m3's cross-lingual signal).
# The locked operating set; imported by retrieve.py.
PER_METRIC_LANG_QUERIES: dict[str, dict[str, str]] = {
    "eng": {
        "revenue":              "consolidated income statement revenue net sales turnover total revenue",
        "operating_profit":     "consolidated income statement operating profit EBIT EBITA operating income result from operations",
        "profit_before_tax":    "consolidated income statement profit before tax loss before tax pre-tax",
        "profit_for_period":    "consolidated income statement profit for the period net profit net income",
        "total_assets":         "consolidated balance sheet total assets sum of assets statement of financial position",
        "total_equity":         "consolidated balance sheet total equity shareholders equity attributable to owners",
        "cash_and_equivalents": "consolidated balance sheet cash and cash equivalents bank balances",
        "cash_flow_operating":  "consolidated cash flow statement net cash from operating activities",
        "cash_flow_investing":  "consolidated cash flow statement net cash from investing activities",
        "cash_flow_financing":  "consolidated cash flow statement net cash from financing activities",
    },
    "fin": {
        "revenue":              "konsernin tuloslaskelma liikevaihto myynti revenue net sales",
        "operating_profit":     "konsernin tuloslaskelma liiketulos liikevoitto EBIT operating profit",
        "profit_before_tax":    "konsernin tuloslaskelma tulos ennen veroja profit before tax",
        "profit_for_period":    "konsernin tuloslaskelma tilikauden tulos kauden tulos profit for the period net profit",
        "total_assets":         "konsernin tase varat yhteensä vastaavaa yhteensä total assets",
        "total_equity":         "konsernin tase oma pääoma yhteensä emoyhtiön omistajille kuuluva oma pääoma total equity",
        "cash_and_equivalents": "konsernin tase rahavarat rahat ja pankkisaamiset cash and cash equivalents",
        "cash_flow_operating":  "konsernin rahavirtalaskelma liiketoiminnan rahavirta liiketoiminnan nettorahavirta operating cash flow",
        "cash_flow_investing":  "konsernin rahavirtalaskelma investointien rahavirta investing cash flow",
        "cash_flow_financing":  "konsernin rahavirtalaskelma rahoituksen rahavirta financing cash flow",
    },
    "swe": {
        "revenue":              "koncernens resultaträkning nettoomsättning omsättning försäljning revenue net sales",
        "operating_profit":     "koncernens resultaträkning rörelseresultat rörelseresultatet EBIT operating profit",
        "profit_before_tax":    "koncernens resultaträkning resultat före skatt profit before tax",
        "profit_for_period":    "koncernens resultaträkning periodens resultat årets resultat profit for the period",
        "total_assets":         "koncernens balansräkning summa tillgångar tillgångar total assets",
        "total_equity":         "koncernens balansräkning eget kapital summa eget kapital hänförligt till moderbolagets aktieägare total equity",
        "cash_and_equivalents": "koncernens balansräkning likvida medel kassa och bank cash and cash equivalents",
        "cash_flow_operating":  "koncernens kassaflödesanalys kassaflöde från den löpande verksamheten operating cash flow",
        "cash_flow_investing":  "koncernens kassaflödesanalys kassaflöde från investeringsverksamheten investing cash flow",
        "cash_flow_financing":  "koncernens kassaflödesanalys kassaflöde från finansieringsverksamheten financing cash flow",
    },
    "nor": {
        "revenue":              "konsernets resultatregnskap driftsinntekter salgsinntekter sum inntekter revenue net sales",
        "operating_profit":     "konsernets resultatregnskap driftsresultat EBIT operating profit",
        "profit_before_tax":    "konsernets resultatregnskap resultat før skatt resultat før skattekostnad profit before tax",
        "profit_for_period":    "konsernets resultatregnskap årets resultat periodens resultat profit for the period",
        "total_assets":         "konsernets balanse sum eiendeler totale eiendeler total assets",
        "total_equity":         "konsernets balanse sum egenkapital egenkapital total equity",
        "cash_and_equivalents": "konsernets balanse kontanter og kontantekvivalenter bankinnskudd cash and cash equivalents",
        "cash_flow_operating":  "konsernets kontantstrømoppstilling kontantstrøm fra driftsaktiviteter operating cash flow",
        "cash_flow_investing":  "konsernets kontantstrømoppstilling kontantstrøm fra investeringsaktiviteter investing cash flow",
        "cash_flow_financing":  "konsernets kontantstrømoppstilling kontantstrøm fra finansieringsaktiviteter financing cash flow",
    },
}
