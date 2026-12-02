import torch
class batch_result_set:
    def __init__(self):
        self.batched_embeddings = []
        self.patient_reference_to_label_results = None
        self.data_y_results = []
        self.data_y_mapped_results = []
        self.patient_to_sequential_mapping = []
        self.batch_results = []
        self.out_results = []

    def collect_batch_results(self, out, patient_to_sequential_mapping, patient_reference_to_label, data):
        self.batched_embeddings.append(out)
        self.patient_reference_to_label_results = patient_reference_to_label
        self.patient_to_sequential_mapping.append(patient_to_sequential_mapping)
        self.data_y_results.append(data.y)

    def save_results(self, batch, out):
        self.out_results.append(out)
        self.batch_results.append(batch)

    def get_results(self):
        return self.batch_results, self.out_results

    def get_batch_results(self):
        embedding_results = torch.cat(self.batched_embeddings)
        batch_patient_reference_results = self.patient_reference_to_label_results
        batch_data_y_results = torch.cat(self.data_y_results)
        batch_data_y_mapped_results = torch.cat(self.data_y_mapped_results)
        patient_to_sequential_mapping = self.patient_to_sequential_mapping
        return (embedding_results, batch_patient_reference_results, batch_data_y_results,
                batch_data_y_mapped_results, patient_to_sequential_mapping)
