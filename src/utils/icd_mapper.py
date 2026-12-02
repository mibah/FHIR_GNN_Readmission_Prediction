from collections import defaultdict

icd_to_category = {
    "A00-B99": "Bestimmte infektiöse und parasitäre Krankheiten",
    "C00-D48": "Neubildungen",
    "D50-D90": "Krankheiten des Blutes und der blutbildenden Organe",
    "E00-E90": "Endokrine, Ernährungs- und Stoffwechselkrankheiten",
    "F00-F99": "Psychische und Verhaltensstörungen",
    "G00-G99": "Krankheiten des Nervensystems",
    "H00-H59": "Krankheiten des Auges und der Augenanhangsgebilde",
    "H60-H95": "Krankheiten des Ohres und des Warzenfortsatzes",
    "I00-I99": "Krankheiten des Kreislaufsystems",
    "J00-J99": "Krankheiten des Atmungssystems",
    "K00-K93": "Krankheiten des Verdauungssystems",
    "L00-L99": "Krankheiten der Haut und der Unterhaut",
    "M00-M99": "Krankheiten des Muskel-Skelett-Systems und des Bindegewebes",
    "N00-N99": "Krankheiten des Urogenitalsystems",
    "O00-O99": "Schwangerschaft, Geburt und Wochenbett",
    "P00-P96": "Bestimmte Zustände, die ihren Ursprung in der Perinatalperiode haben",
    "Q00-Q99": "Angeborene Fehlbildungen, Deformitäten und Chromosomenanomalien",
    "R00-R99": "Symptome und abnorme klinische und Laborbefunde",
    "S00-T98": "Verletzungen, Vergiftungen und bestimmte andere Folgen äußerer Ursachen",
    "V01-Y84": "Äußere Ursachen von Morbidität und Mortalität",
    "Z00-Z99": "Faktoren, die den Gesundheitszustand beeinflussen und zur Inanspruchnahme des Gesundheitswesens führen",
    "U00-U99": "Schlüsselnummern für besondere Zwecke"
}


def map_icd_to_categories(icd_codes):
    category_count = defaultdict(int)

    def get_icd_range(icd_code):
        for range_str in icd_to_category.keys():
            start_code, end_code = range_str.split("-")
            if start_code <= icd_code <= end_code:
                return range_str
        return None

    for code in icd_codes:
        icd_range = get_icd_range(code)
        if icd_range:
            category_count[icd_range] += 1

    return dict(category_count)
