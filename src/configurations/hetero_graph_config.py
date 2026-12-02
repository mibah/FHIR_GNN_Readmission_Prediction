class hetero_graph_config():
    def __init__(self):
        self.node_types = {
            "Procedure": 0,
            "ServiceRequest": 1,
            "DiagnosticReport": 2,
            "Encounter": 3,
            "Observation": 4,
            "ClinicalImpression": 5,
            "MedicationRequest": 6,
            "ImagingStudy": 7,
            "Specimen": 8,
            "MedicationAdministration": 9,
            "MedicationStatement": 10,
            "Condition": 11,
            "Careplan": 12,
            "Account": 13,
            "Coverage": 14,
            "Patient": 15,
            "ATC": 16,
            "None": 17
        }
        self.icd_codes = ['C43', 'C34', 'C91', 'C50', 'C22', 'C56']
        self.icd_codes_19 = ['C15', 'C16', 'C18', 'C19', 'C20', 'C22', 'C25', 'C44', 'C54', 'C55', 'C56', 'C61', 'C64', 'C67', 'C71', 'C91', 'C43', 'C34', 'C50', 'C22']

    def get_labels(self, graph_label_key):
        if graph_label_key == "mortality":
            mapping = {"alive": 0, "died": 1}
        elif graph_label_key == "readmission":
            mapping = {"No": 0, "Yes": 1}
        elif graph_label_key == "class":
            return graph_label_key, self.icd_codes
        mapping_list = list(mapping.keys())
        return graph_label_key, mapping_list
