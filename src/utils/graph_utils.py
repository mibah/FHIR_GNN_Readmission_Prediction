import torch
import numpy as np
from torch_geometric.transforms import RandomLinkSplit
import torch.nn.functional as F

class Supervised_utils():
    def get_node_labels(self, nodes):
        all_labels_node_type = []
        label_node_type_mapping = {}
        for label_value, (node_type, node_list) in enumerate(nodes.items()):
            node_type_count = len(node_list)
            labels = torch.full((node_type_count,), label_value, dtype=torch.long)
            all_labels_node_type.append(labels)
            if label_value not in label_node_type_mapping:
                label_node_type_mapping[node_type] = label_value

        node_labels_flat = torch.cat(all_labels_node_type, dim=0)

        all_labels_patient_id = []
        label_patient_id_mapping = {}
        patient_counter = 0
        for label_value, (node_type, node_list) in enumerate(nodes.items()):
            for node in node_list:
                patient_reference = node["attributes"]["patient_reference"]
                if patient_reference not in label_patient_id_mapping:
                    label_patient_id_mapping[patient_reference] = patient_counter
                    all_labels_patient_id.append(patient_counter)
                    patient_counter += 1
                else:
                    mapped_patient_id = label_patient_id_mapping[patient_reference]
                    all_labels_patient_id.append(mapped_patient_id)

        return node_labels_flat, label_node_type_mapping, all_labels_patient_id

    def get_patient_list(self, patient_references_set):
        patient_list = list(patient_references_set)
        structured_patient_list = [{"attributes": {"patient_reference": patient}} for patient in patient_list]
        return structured_patient_list

    def get_patient_mapping(self, batches):

        patient_reference_mapping = {}
        for batch_idx in batches:
            patient_reference_mapping_instance = batches[batch_idx]["patient_graph_id_mapping"]
            patient_reference_mapping.update(patient_reference_mapping_instance)

        return patient_reference_mapping

    def get_patient_labels(self, nodes, batches):
        patient_graph_id_mapping = self.get_patient_mapping(batches)

        node_patient_labels_list = []
        for idx, (node_type, node_list) in enumerate(nodes.items()):
            node_patient_labels = torch.zeros((len(node_list),), dtype=torch.long)
            for node_count_idx, node in enumerate(node_list):
                node_patient_reference = node["attributes"]["patient_reference"]
                graph_id = patient_graph_id_mapping[node_patient_reference]
                node_patient_labels[node_count_idx] = graph_id
            node_patient_labels_list.append(node_patient_labels)

        node_patient_labels = torch.cat(node_patient_labels_list, dim=0)
        return node_patient_labels, patient_graph_id_mapping

    def get_patient_labels_neo4j(self, nodes, patient_references_set):
        patient_reference_mapping = self.get_patient_mapping(nodes, patient_references_set)

        node_patient_labels_list = []
        for idx, (node_type, node_list) in enumerate(nodes.items()):
            node_patient_labels = torch.zeros((len(node_list),), dtype=torch.long)
            for node_count_idx, node in enumerate(node_list):
                if node_type == "Patient":
                    node_idx = patient_reference_mapping["Patient/" + node["attributes"]["patient_reference"]]
                else:
                    node_idx = patient_reference_mapping[node["attributes"]["patient_reference"]]
                node_patient_labels[node_count_idx] = node_idx
            node_patient_labels_list.append(node_patient_labels)

        node_patient_labels = torch.cat(node_patient_labels_list, dim=0)
        return node_patient_labels, patient_reference_mapping

    def metapath_filter_node_labels(self, sampled_node_types, nodes, labels, node_type_to_idx, ):
        selected_classes = []
        for idx, (node_type, node_list) in enumerate(nodes.items()):
            if node_type in sampled_node_types:
                selected_classes.append(node_type_to_idx[node_type])

        selected_classes_tensor = torch.FloatTensor(selected_classes)
        mask = torch.isin(labels, selected_classes_tensor)
        sampled_labels = labels[mask]
        meta_path_based_labels = torch.zeros_like(sampled_labels, dtype=torch.long)
        current_index = 0
        for i in range(1, len(sampled_labels)):
            if sampled_labels[i] != sampled_labels[i - 1]:
                current_index += 1
            meta_path_based_labels[i] = current_index
        meta_path_based_labels[0] = 0
        sampled_labels = meta_path_based_labels
        return sampled_labels

    def metapath_filter_node_labels_patient(self, sampled_node_types, nodes,
                                            patient_association):

        node_labels_flat, node_type_to_label, _ = self.get_node_labels(nodes)

        selected_classes = []
        for idx, (node_type, node_list) in enumerate(nodes.items()):
            if node_type in sampled_node_types:
                selected_classes.append(node_type_to_label[node_type])

        selected_classes_tensor = torch.FloatTensor(selected_classes)
        mask = torch.isin(node_labels_flat, selected_classes_tensor)
        sampled_labels = node_labels_flat[mask]
        masked_patient_association = patient_association[mask]
        meta_path_based_labels = torch.zeros_like(sampled_labels, dtype=torch.long)
        current_index = 0
        for i in range(1, len(sampled_labels)):
            if sampled_labels[i] != sampled_labels[i - 1]:
                current_index += 1
            meta_path_based_labels[i] = current_index
        meta_path_based_labels[0] = 0
        sampled_labels = meta_path_based_labels
        return masked_patient_association

    def cast_patient_indexes_to_sequential(self, batch):
        unique_values, inverse_indices = torch.unique(batch, return_inverse=True)
        return inverse_indices

    def reverse_patient_indexes(self, sampled_labels_flat_sequential, sampled_patient_labels_flat):
        sampled_labels_flat_sequential_list = sampled_labels_flat_sequential.tolist()
        sampled_patient_labels_flat_list = sampled_patient_labels_flat.tolist()
        patient_to_sequential_mapping = dict(zip(sampled_labels_flat_sequential_list, sampled_patient_labels_flat_list))
        return patient_to_sequential_mapping

    import numpy as np
    def readout_deprecated(self, patient_embeddings, nodes, node_patient_labels, sampled_node_types, patient_count,
                           embedding_dimension_p):
        offset = 0
        node_indices_of_labels_dict = {}

        for idx, (node_type, node_list) in enumerate(nodes.items()):
            length = len(node_list)
            node_indices_of_labels_dict[node_type] = node_patient_labels[offset:offset + length]
            offset += length

        offset = 0
        node_embeddings_split = {}
        for idx, (node_type, node_list) in enumerate(nodes.items()):
            if sampled_node_types is None or node_type in sampled_node_types:
                length = len(node_list)
                node_embeddings_split[node_type] = patient_embeddings[offset:offset + length, :]
                offset += length

        embedding_dimension = embedding_dimension_p
        aggregated_embeddings = np.zeros((patient_count, embedding_dimension))
        for i in range(patient_count):
            patient_vectors = []
            for idx, (node_type, node_list) in enumerate(nodes.items()):
                if sampled_node_types is None or node_type in sampled_node_types:
                    node_indices_mask = np.where(node_indices_of_labels_dict[node_type] == i)[0]

                    if len(node_indices_mask) > 0:

                        relevant_vectors = node_embeddings_split[node_type][node_indices_mask]
                        patient_vectors.extend(relevant_vectors)

            patient_mean = np.mean(patient_vectors, axis=0)
            aggregated_embeddings[i, :] = patient_mean
        return aggregated_embeddings

    def get_readout_mapping(self, batch):
        batch_node_mapping = batch["batch_node_mapping"]
        node_patient_mapping = batch["node_patient_mapping"]
        patient_graph_id_mapping = batch["patient_graph_id_mapping"]
        node_to_patient_mapping_idx = []

        for embedding_idx in range(0, len(batch_node_mapping)):
            node_id = batch_node_mapping[embedding_idx]
            patient_id = node_patient_mapping[node_id]
            patient_index = patient_graph_id_mapping[patient_id]
            node_to_patient_mapping_idx.append(patient_index)

        smallest_value = min(node_to_patient_mapping_idx)
        if smallest_value != 0:
            node_to_patient_mapping_idx = [
                value - smallest_value for value in node_to_patient_mapping_idx
            ]

        return node_to_patient_mapping_idx

    def readout(self, embedding_dimension_p, batch, out, non_linear=True):

        node_patient_mapping = batch["node_patient_mapping"]
        batch_node_mapping = batch["batch_node_mapping"]

        patient_count = int(batch["stats"]["batch_size"])
        patient_map = {}

        if len(out) != len(batch_node_mapping):
            print("Some Node IDs are dropped")
        for embedding_idx in range(0, len(out)):
            node_id = batch_node_mapping[embedding_idx]
            patient_id = node_patient_mapping[node_id]

            if patient_id not in patient_map:
                patient_map[patient_id] = []
                patient_map[patient_id].append(out[embedding_idx, :])
            else:
                patient_map[patient_id].append(out[embedding_idx, :])

        embedding_dimension = embedding_dimension_p
        aggregated_embeddings = np.zeros((patient_count, embedding_dimension))

        embedding_labels = []
        for i, patient_id in enumerate(patient_map.keys()):
            relevant_vectors = torch.stack(patient_map[patient_id])


            patient_mean = torch.mean(relevant_vectors, dim=0)

            if non_linear is True:
                non_linear_transformed = F.relu(relevant_vectors)
                graph_representation = torch.sum(non_linear_transformed, dim=0)
                aggregated_embeddings[i, :] = patient_mean
                embedding_labels.append(patient_id)
                continue

            aggregated_embeddings[i, :] = patient_mean
            embedding_labels.append(patient_id)

        return aggregated_embeddings, embedding_labels


    def merge_batches(self, batches):
        batch_size = 0
        global_index = 0
        global_node_mapping = {}
        all_patient_class_mapping = {}
        all_node_patient_mapping = {}

        batch_test_set = {}
        test_set = {}

        for batch in batches:
            batch_node_mapping = batch["batch_node_mapping"]
            patient_class_mapping = batch["patient_class_mapping"]
            node_patient_mapping = batch["node_patient_mapping"]

            for index in range(0, len(batch_node_mapping.keys())):
                global_node_mapping[global_index] = batch_node_mapping[index]
                global_index += 1

            for patient_id in patient_class_mapping.keys():
                all_patient_class_mapping[patient_id] = patient_class_mapping[patient_id]

            for node_id in node_patient_mapping.keys():
                all_node_patient_mapping[node_id] = node_patient_mapping[node_id]

            batch_size += int(batch["stats"]["batch_size"])

        concatenated_batch = {
            "batch_node_mapping": global_node_mapping,
            "patient_class_mapping": all_patient_class_mapping,
            "node_patient_mapping": all_node_patient_mapping,
            "stats": {
                "batch_size": batch_size
            }
        }
        return concatenated_batch

    def merge_out(self, out):
        global_out = torch.cat(out, dim=0)
        return global_out

    def create_node_mask(self, data_split, num_nodes):
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        unique_nodes = data_split.pos_edge_label_index.unique()
        mask[unique_nodes] = True
        return mask

    def generate_node_masks(self, data):
        transform = RandomLinkSplit(is_undirected=False,
                                    split_labels=True,
                                    num_val=0.1,
                                    num_test=0.1)

        num_nodes = data.num_nodes
        train_data, val_data, test_data = transform(data)
        data.train_mask = self.create_node_mask(train_data, num_nodes)
        data.val_mask = self.create_node_mask(val_data, num_nodes)
        data.test_mask = self.create_node_mask(test_data, num_nodes)
        return data

    def count_parameters(self, model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)


    def get_all_predictions(self, model, batches, device, batch_container):
        model.eval()
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch_idx in batches:
                batch = batches[batch_idx]
                data = batch["data"].to(device)
                labels = batch["graph_labels"].to(device)

                batch_readout_labels = torch.tensor(self.get_readout_mapping(batch)).to(device)
                context_features = batch["context_features"]["context_features"]

                if model.__class__.__name__ == "MLP":
                    out = model(data.x, torch.tensor(batch_readout_labels), context_features, return_embeddings=False)
                elif model.__class__.__name__ == "HGT" or model.__class__.__name__ == "HGCN":
                    out = model(data.x_dict, data.edge_index_dict, batch_readout_labels, return_embeddings=False,
                                context_features=context_features)
                else:
                    out = model(data.x, data.edge_index, batch_readout_labels, context_features, return_embeddings=False)

                all_predictions.append(out.cpu())
                all_labels.append(labels.cpu())

                batch_container.save_results(batch, out)

        return torch.cat(all_predictions, dim=0), torch.cat(all_labels, dim=0), batch_container
