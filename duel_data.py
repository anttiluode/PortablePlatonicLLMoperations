"""Frozen country -> city facts. See DUEL.md for the label convention and sources."""
import random,re
from tasks import NOUNS

OPS=("capital","largest")
# Factual labels, not population estimates. English spellings fixed in advance.
# Exclude changing/disputed or multiple capitals and clearly competing definitions.
ROWS=(
 ("Australia","Canberra","Sydney"),
 ("Belize","Belmopan","Belize City"),
 ("Brazil","Brasilia","Sao Paulo"),
 ("Burundi","Gitega","Bujumbura"),
 ("Canada","Ottawa","Toronto"),
 ("China","Beijing","Shanghai"),
 ("Ecuador","Quito","Guayaquil"),
 ("Ivory Coast","Yamoussoukro","Abidjan"),
 ("Kazakhstan","Astana","Almaty"),
 ("Morocco","Rabat","Casablanca"),
 ("Myanmar","Naypyidaw","Yangon"),
 ("New Zealand","Wellington","Auckland"),
 ("Nigeria","Abuja","Lagos"),
 ("Pakistan","Islamabad","Karachi"),
 ("Tanzania","Dodoma","Dar es Salaam"),
 ("Turkey","Ankara","Istanbul"),
 ("United Arab Emirates","Abu Dhabi","Dubai"),
 ("United States","Washington, D.C.","New York City"),
 ("Vietnam","Hanoi","Ho Chi Minh City"),
 ("Cameroon","Yaounde","Douala"),
 ("Gambia","Banjul","Serrekunda"),
 ("San Marino","San Marino","Serravalle"),
 ("Liechtenstein","Vaduz","Schaan"),
 ("Switzerland","Bern","Zurich"),
)
# Report separately rather than hiding these known definition-sensitive cases.
SENSITIVE={"Australia","China","Ecuador","Vietnam","Cameroon","Gambia","San Marino",
           "Liechtenstein","Switzerland"}
CUE={"capital":"Return the capital city.","largest":"Return the largest city by population."}

def split(seed):
    # Stratify definition-sensitive cases; no test-based exclusions.
    rng=random.Random(seed)
    core=[r for r in ROWS if r[0] not in SENSITIVE]
    sensitive=[r for r in ROWS if r[0] in SENSITIVE]
    rng.shuffle(core);rng.shuffle(sensitive)
    out={"fit":core[:5]+sensitive[:3],"val":core[5:9]+sensitive[3:6],
         "test":core[9:]+sensitive[6:]}
    for rows in out.values():rng.shuffle(rows)
    return out

def blocked():
    words=set("input result object capital largest city population return country countries".split()) | set(NOUNS)
    for row in ROWS:
        for s in row:words.update(re.findall(r"\w+",s.lower()))
    # ASCII/diacritic variants and common aliases; exact-word filtering is not semantic exclusion.
    words.update("brasília são yaoundé zürich türkiye usa uae america burma côte ivoire".split())
    return words
