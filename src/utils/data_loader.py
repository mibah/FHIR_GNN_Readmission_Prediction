from torch_geometric.data import HeteroData
import torch
import torch_geometric.transforms as T
from neo4j import GraphDatabase
import json
from torch_geometric.data import HeteroData
from collections import defaultdict
from torch_geometric.data import Data
import os
import pickle
import math
import random
import torch.nn.init as init
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.model_selection import KFold

from src.utils.comorbidity_score import compute_score_for_patient, compute_lace_score
from src.utils.ops_mapper import map_ops_to_categories, ops_to_category
from src.utils.icd_mapper import map_icd_to_categories, icd_to_category
from sklearn.preprocessing import StandardScaler
from nltk.metrics import edit_distance
import time
from datetime import datetime

class data_loader():
    def get_nodes(self, tx, label):
        query = f"MATCH (n:{label}) RETURN id(n) AS id, properties(n) AS attributes"
        result = tx.run(query)
        return [{"id": record["id"], "attributes": record["attributes"]} for record in result]

    def get_relationships(self, tx, start_label, end_label, rel_type):
        query = f"""
            MATCH (a:{start_label})-[r:{rel_type}]-(b:{end_label})
            RETURN id(a) AS source, id(b) AS target, type(r) AS type
            """
        result = tx.run(query)
        return [{"source": record["source"], "target": record["target"], "type": record["type"]} for record in result]

    def get_fhir_hetero_data(self):
        uri = "bolt://localhost:7687"
        user = "neo4j"
        password = ""

        driver = GraphDatabase.driver(uri, auth=(user, password))

        config = {
            "nodes": {
                "Patient": {
                    "label": "Patient"
                },
                "Encounter": {
                    "label": "Encounter"
                },
                "Condition": {
                    "label": "Condition"
                }
            },
            "edges": [
                {
                    "start_label": "Patient",
                    "end_label": "Encounter",
                    "type": "ENCOUNTER"
                },
                {
                    "start_label": "Encounter",
                    "end_label": "Condition",
                    "type": "ENCOUNTER"
                }
            ]
        }

        patient_references_set = set()

        with driver.session() as session:
            nodes = {}
            for node_type, properties in config["nodes"].items():
                nodes[node_type] = session.read_transaction(self.get_nodes, properties["label"])

            relationships = {}
            for edge in config["edges"]:
                key = (edge["start_label"], edge["end_label"], edge["type"])
                relationships[key] = session.read_transaction(
                    self.get_relationships,
                    edge["start_label"],
                    edge["end_label"],
                    edge["type"]
                )
        patient_references_mapping = {}
        for idx, node in enumerate(nodes["Patient"]):
            patient_references_mapping["Patient/" + node["attributes"]["patient_reference"]] = idx
            patient_references_set.add("Patient/" + node["attributes"]["patient_reference"])

        data = HeteroData()
        num_features = 16

        for node_type, node_list in nodes.items():
            num_nodes_per_type = len(node_list)
            data[node_type].x = torch.rand((num_nodes_per_type, num_features), dtype=torch.float)

        node_id_to_idx = {}

        for node_type, node_list in nodes.items():
            node_id_to_idx[node_type] = {node['id']: idx for idx, node in enumerate(node_list)}

        for (start_label, end_label, edge_type), edge_list in relationships.items():
            src_idx = node_id_to_idx[start_label]
            tgt_idx = node_id_to_idx[end_label]
            data[start_label, edge_type, end_label].edge_index = torch.tensor([
                [src_idx[rel['source']] for rel in edge_list],
                [tgt_idx[rel['target']] for rel in edge_list]
            ], dtype=torch.long)
        data = T.ToUndirected()(data)

        return nodes, data, patient_references_set

    def load_graph_from_json(self, file_path):
        with open(file_path, 'r') as file:
            data = json.load(file)

        graph_label = data['attributes']['class']

        edges = []
        for edge in data.get('edges', []):
            source_type, source_id = edge['source'].split(":")
            target_type, target_id = edge['target'].split(":")
            edge_label = edge['attributes'].get('label', '')
            edges.append((source_type, source_id, target_type, target_id, edge_label))

        nodes = {}
        for node in data.get('nodes', []):
            node_type, node_id = node['key'].split(":")
            node_label = node['attributes'].get('label', '')
            if node_type not in nodes:
                nodes[node_type] = {}
            nodes[node_type][node_id] = node_label

        return nodes, edges, graph_label

    def list_json_files(self, directory):
        json_files = [f for f in os.listdir(directory) if f.endswith('.json')]
        return json_files

    def group_filenames_by_number(self, file_list):
        number_to_filenames = defaultdict(list)

        for file_name in file_list:
            number = file_name[4:].split('_')[0]

            number_to_filenames[number].append(file_name)

        return number_to_filenames


    def load_hetero_batch_from_json(self,
                                    directory_path,
                                    batch_size,
                                    label_codes,
                                    node_types,
                                    num_features,
                                    super_node=False,
                                    temp_file_path=None,
                                    refresh_graph=False,
                                    embedding_path='./embeddings/embeddings_dict.pkl',
                                    embedding_type="xavier",
                                    graph_label_key="class",
                                    context_drop=None):

        batches = self.load_batches(temp_file_path)
        if batches is not None and refresh_graph == False:
            return batches
        else:
            json_file_list = self.list_json_files(directory_path)

            json_file_list = self.reorder_and_balance_batches(directory_path, json_file_list, batch_size, graph_label_key)

            global_node_id = 0
            graph_id = 0
            node_global_mapping = {}
            label_codes_mapping = {code: idx for idx, code in enumerate(label_codes)}

            batches = {}
            for batch_idx in range(0, len(json_file_list), batch_size):
                print(f"start loading batch index {batch_idx}")
                batch_files = json_file_list[batch_idx:batch_idx + batch_size]
                edges = []
                nodes = {}
                adjacency_global_node_mapping = {}
                adjacency_patient_mapping = {}
                adjacency_icd_mapping = {}
                node_patient_mapping = {}
                patient_class_mapping = {}
                batch_node_id = 0
                node_batch_mapping = {}
                batch_node_mapping = {}
                node_int_mapping = {}
                int_node_mapping = {}
                edge_indices = {}
                patient_graph_id_mapping = {}
                node_embeddings_as_signals = {}

                hetero_data = HeteroData()
                hetero_data.y = torch.zeros(0)
                node_labels = torch.zeros(0)
                graph_labels = torch.zeros(0)
                hetero_data.patient_id = torch.zeros(0)

                in_features_tree = {}
                in_features_tree["Condition"] = []
                in_features_tree["Age"] = []
                in_features_tree["Sex"] = []
                in_features_tree["state"] = []

                in_features_tree["total_procedures_performed"] = []
                in_features_tree["avg_day_between_visits"] = []
                in_features_tree["EMER_visits"] = []
                in_features_tree["avg_length_prev_stays"] = []
                in_features_tree["count_prev_stays"] = []
                in_features_tree["organizations_involved"] = []
                in_features_tree["count_diagnostic_report"] = []
                in_features_tree["total_medication_count"] = []
                in_features_tree["total_procedures_performed"] = []

                in_features_tree["encounter_type"] = []
                in_features_tree["duration_stay"] = []
                in_features_tree["prescription_count"] = []
                in_features_tree["servicerequest_count"] = []
                in_features_tree["observation_count"] = []
                in_features_tree["readmission"] = []

                for adjacency_idx, file_path in enumerate(batch_files):
                    global_node_mapping = {}
                    with open(directory_path + "/" + file_path, 'r') as file:
                        data = json.load(file)

                    graph_label = data["attributes"][graph_label_key]
                    unique_patient_id = data["attributes"]["patient_reference"]
                    graph_label_encoded = label_codes_mapping[graph_label]

                    unique_patient_id = f"{graph_label}_" + unique_patient_id

                    for node in data.get('nodes', []):
                        node_type, node_id = node['key'].split(":")
                        if node_type not in nodes:
                            nodes[node_type] = []
                        node["attributes"]["patient_reference"] = unique_patient_id
                        nodes[node_type].append(node)

                        if super_node == True:
                            if "Patient" not in nodes:
                                nodes["Patient"] = []
                                patient_id = unique_patient_id
                                patient_node = {"attributes": {"label": "Patient:" + unique_patient_id,
                                                               "patient_reference": unique_patient_id},
                                                "key": "Patient:" + unique_patient_id}
                                nodes["Patient"].append(patient_node)

                                if patient_id not in global_node_mapping:
                                    global_node_mapping[patient_id] = global_node_id
                                    node_patient_mapping[node_id] = unique_patient_id
                                    global_node_id += 1
                            edges.append((node_type, node_id, "Patient", patient_id, "is-a"))
                            node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                            node_type_label = "Patient"
                            node_type_index = node_types[node_type_label]
                            y = torch.tensor([node_type_index])
                            node_labels = torch.cat((node_labels, y))

                        if node_id not in global_node_mapping:
                            node_global_mapping[node_id] = global_node_id
                            global_node_mapping[global_node_id] = node_id
                            global_node_id += 1

                        node_patient_mapping[node_id] = unique_patient_id

                        node_batch_mapping[node_id] = batch_node_id
                        batch_node_mapping[batch_node_id] = node_id
                        batch_node_id += 1

                        node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                        node_type_label = node["attributes"]["label"].split(":")[0]
                        node_type_index = node_types[node_type_label]
                        y = torch.tensor([node_type_index])
                        node_labels = torch.cat((node_labels, y))

                    adjacency_global_node_mapping[adjacency_idx] = global_node_mapping
                    adjacency_patient_mapping[adjacency_idx] = unique_patient_id
                    adjacency_icd_mapping[adjacency_idx] = graph_label_encoded

                    patient_graph_id_mapping[unique_patient_id] = graph_id
                    patient_class_mapping[unique_patient_id] = graph_label
                    graph_id = graph_id + 1

                    hetero_data, graph_labels = self.get_hetero_labels(hetero_data, graph_label_encoded, graph_labels)
                    edges = self.get_edge_data(edges=edges, data=data)

                    in_features_tree["Condition"].append(data["attributes"]["class"])
                    if "demographics" in data["attributes"]:
                        in_features_tree["Age"].append(data["attributes"]["demographics"]["Age"])
                        in_features_tree["Sex"].append(data["attributes"]["demographics"]["Sex"])
                        in_features_tree["state"].append(data["attributes"]["demographics"]["State"])

                    if "prior_utilization" in data["attributes"]:
                        in_features_tree["total_procedures_performed"].append(data["attributes"]["prior_utilization"]["total_procedures_performed"])
                        in_features_tree["avg_day_between_visits"].append(data["attributes"]["prior_utilization"]["avg_day_between_visits"])
                        in_features_tree["EMER_visits"].append(data["attributes"]["prior_utilization"]["EMER_visits"])
                        in_features_tree["avg_length_prev_stays"].append(data["attributes"]["prior_utilization"]["avg_length_prev_stays"])
                        in_features_tree["count_prev_stays"].append(data["attributes"]["prior_utilization"]["count_prev_stays"])
                        in_features_tree["organizations_involved"].append(data["attributes"]["prior_utilization"]["organizations_involved"])
                        in_features_tree["count_diagnostic_report"].append(data["attributes"]["prior_utilization"]["count_diagnostic_report"])
                        in_features_tree["total_medication_count"].append(data["attributes"]["prior_utilization"]["total_medication_count"])

                    if "stay" in data["attributes"]:
                        in_features_tree["encounter_type"].append(data["attributes"]["stay"]["encounter_type"])
                        in_features_tree["duration_stay"].append(data["attributes"]["stay"]["duration_stay"])
                        in_features_tree["prescription_count"].append(data["attributes"]["stay"]["medication_count"])
                        in_features_tree["servicerequest_count"].append(data["attributes"]["stay"]["servicerequest_count"])
                        in_features_tree["observation_count"].append(data["attributes"]["stay"]["observation_count"])
                        in_features_tree["readmission"].append(data["attributes"]["stay"]["readmission"])

                for node_type, node_list in nodes.items():
                    if embedding_type == "xavier":


                        embeddings_p = self.initialize_precalculated_hetero_node_embeddings(node_type, node_list,
                                                                                            node_types, num_features,
                                                                                            embedding_path)
                    elif embedding_type == "translational":
                        embeddings_p = self.initialize_homo_node_embeddings(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)
                    elif embedding_type == "bfarm":

                        embeddings_p = self.initialize_het_bfarm_embeddings(node_list, node_batch_mapping, num_features,
                                                                            embedding_path)

                    embeddings = embeddings_p
                    node_embeddings_as_signals[node_type] = embeddings
                    hetero_data[node_type].x = embeddings


                for node_type, node_list in nodes.items():
                    node_int_mapping[node_type] = {node["key"].split(":")[1]: idx for idx, node in enumerate(node_list)}
                    int_node_mapping[node_type] = {idx: node["key"].split(":")[1] for idx, node in enumerate(node_list)}

                hetero_batch_node_list = {}
                cumulative_offset = 0
                for type in int_node_mapping.keys():
                    hetero_batch_node_dict = int_node_mapping[type]
                    hetero_batch_node_list.update({k + cumulative_offset: v for k, v in hetero_batch_node_dict.items()})
                    cumulative_offset += len(hetero_batch_node_dict)


                for source_type, source_id, target_type, target_id, edge_label in edges:
                    src_idx = node_int_mapping[source_type][source_id]
                    tgt_idx = node_int_mapping[target_type][target_id]

                    if (source_type, edge_label, target_type) not in edge_indices:
                        edge_indices[(source_type, edge_label, target_type)] = {"source": [], "target": []}

                    edge_indices[(source_type, edge_label, target_type)]["source"].append(src_idx)
                    edge_indices[(source_type, edge_label, target_type)]["target"].append(tgt_idx)

                for (source_type, edge_label, target_type), indices in edge_indices.items():
                    hetero_data[source_type, edge_label, target_type].edge_index = torch.tensor(
                        [indices["source"], indices["target"]],
                        dtype=torch.long
                    )

                hetero_data = T.ToUndirected()(hetero_data)

                if context_drop is not None:
                    for context_to_drop in context_drop:
                        if context_to_drop in in_features_tree:
                            del in_features_tree[context_to_drop]

                context_features = pd.DataFrame(in_features_tree)
                context_features, context_features_mappings = self.encode_categorical_features(context_features)

                if context_drop == "all":
                    context_features = None


                batches[batch_idx] = {"node_patient_mapping": node_patient_mapping,
                                      "adjacency_global_node_mapping": adjacency_global_node_mapping,
                                      "batch_node_mapping": hetero_batch_node_list,
                                      "adjacency_patient_mapping": adjacency_patient_mapping,
                                      "adjacency_icd_mapping": adjacency_icd_mapping,
                                      "patient_graph_id_mapping": patient_graph_id_mapping,
                                      "node_embeddings_as_signals": node_embeddings_as_signals,
                                      "patient_class_mapping": patient_class_mapping,
                                      "data": hetero_data,
                                      "node_labels": node_labels,
                                      "graph_labels": graph_labels,
                                      "raw": {"nodes": nodes, "edges": edges},
                                      "stats": {"num_nodes": len(node_global_mapping),
                                                "batch_size": batch_size
                                                },
                                      "context_features": {
                                          "context_features": context_features,
                                          "mappings": context_features_mappings
                                      }
                                      }
            self.save_batches(batches, temp_file_path)
            return batches

    def create_heterodata(self, nodes, edges):
        data = HeteroData()

        for node_type, node_dict in nodes.items():
            node_ids = list(node_dict.keys())
            data[node_type].x = torch.rand((16, 64), dtype=torch.float)

        for source_type, source_id, target_type, target_id, edge_label in edges:
            edge_key = (source_type, edge_label, target_type)

            if edge_key not in data.edge_types:
                data[source_type, edge_label, target_type].edge_index = torch.empty((2, 0), dtype=torch.long)

            src_index = list(nodes[source_type].keys()).index(source_id)
            tgt_index = list(nodes[target_type].keys()).index(target_id)

            new_edge_index = torch.tensor([[src_index], [tgt_index]], dtype=torch.long)
            data[source_type, edge_label, target_type].edge_index = torch.cat(
                [data[source_type, edge_label, target_type].edge_index, new_edge_index], dim=1
            )

        return data

    def load_full_patient_graph(self, directory_path,
                                  batch_size,
                                  num_features,
                                  temp_file_path=None,
                                  refresh_graph=False,
                                  with_features=None,
                                  super_node=False,
                                  embedding_path='./embeddings/embeddings_dict.pkl'):

        batches = self.load_batches(temp_file_path)
        if batches is not None and refresh_graph is False:
            return batches, set()
        else:
            json_file_list = self.list_json_files(directory_path)

            global_node_id = 0
            node_global_mapping = {}
            graph_id = 0

            batches = {}
            for batch_idx in range(0, len(json_file_list), batch_size):
                print(f"start loading batch index {batch_idx}")
                batch_files = json_file_list[batch_idx:batch_idx + batch_size]

                adjacency_global_node_mapping = {}
                batch_node_mapping = {}
                adjacency_patient_mapping = {}
                node_patient_mapping = {}
                test_node_patient_mapping = {}
                patient_graph_id_mapping = {}
                patient_class_mapping = {}
                batch_node_id = 0
                node_batch_mapping = {}
                batch_node_mapping = {}

                edges = []
                nodes = {}
                src_indices = []
                dst_indices = []
                edge_types = []
                edge_type_mapping = {}
                edge_type_counter = 0
                homo_data = Data()
                homo_data.y = torch.zeros(0)
                if super_node == True:
                    nodes["Patient"] = []

                for adjacency_idx, file_path in enumerate(batch_files):
                    global_node_mapping = {}
                    with open(directory_path + "/" + file_path, 'r') as file:
                        data = json.load(file)

                    graph_label = data["attributes"]["class"]
                    unique_patient_id = data["attributes"]["patient_reference"]
                    unique_patient_id = f"{graph_label}_" + unique_patient_id

                    if super_node == True:
                        if "Patient" not in nodes or unique_patient_id not in nodes["Patient"]:
                            patient_node = {"attributes": {"label": "Patient:" + unique_patient_id,
                                                           "patient_reference": unique_patient_id},
                                            "key": "Patient:" + unique_patient_id}
                            nodes["Patient"].append(patient_node)

                            if unique_patient_id not in global_node_mapping:
                                node_global_mapping[unique_patient_id] = global_node_id
                                global_node_mapping[global_node_id] = unique_patient_id
                                global_node_id += 1

                            node_patient_mapping[unique_patient_id] = unique_patient_id
                            node_batch_mapping[unique_patient_id] = batch_node_id
                            batch_node_mapping[batch_node_id] = unique_patient_id
                            batch_node_id += 1

                    for node in data.get('nodes', []):
                        node_type, node_id = node['key'].split(":")
                        if node_type not in nodes:
                            nodes[node_type] = []
                        node["attributes"]["patient_reference"] = unique_patient_id
                        nodes[node_type].append(node)

                        if node_id not in node_global_mapping:
                            node_global_mapping[node_id] = global_node_id
                            global_node_mapping[global_node_id] = node_id
                            global_node_id += 1

                        node_patient_mapping[node_id] = unique_patient_id

                        node_batch_mapping[node_id] = batch_node_id
                        batch_node_mapping[batch_node_id] = node_id
                        batch_node_id += 1

                        node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                        node_type_label = node["attributes"]["label"].split(":")[0]
                        node_type_index = node_types[node_type_label]
                        homo_data.y = torch.cat((homo_data.y, torch.tensor([node_type_index])))

                        if super_node == True:
                            edge_label = "is-a"
                            src_idx = node_batch_mapping[unique_patient_id]
                            dst_idx = node_batch_mapping[node_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                            src_idx = node_batch_mapping[node_id]
                            dst_idx = node_batch_mapping[unique_patient_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])
                    adjacency_global_node_mapping[adjacency_idx] = global_node_mapping
                    adjacency_patient_mapping[adjacency_idx] = unique_patient_id

                    patient_graph_id_mapping[unique_patient_id] = graph_id
                    patient_class_mapping[unique_patient_id] = graph_label
                    graph_id = graph_id + 1

                    for edge in data.get('edges', []):
                        source_type, source_id = edge['source'].split(":")
                        target_type, target_id = edge['target'].split(":")
                        edge_label = edge['attributes'].get('label', '')

                        src_idx = node_batch_mapping[source_id]
                        dst_idx = node_batch_mapping[target_id]

                        src_indices.append(int(src_idx))
                        dst_indices.append(int(dst_idx))

                        if edge_label not in edge_type_mapping:
                            edge_type_mapping[edge_label] = edge_type_counter
                            edge_type_counter += 1

                        edge_types.append(edge_type_mapping[edge_label])

                if with_features:
                    embeddings = self.initialize_homo_node_embeddings(nodes, node_batch_mapping, num_features,
                                                                      embedding_path)
                    homo_data.x = embeddings

                edge_indices = torch.tensor([src_indices, dst_indices], dtype=torch.long)
                edge_types_tensor = torch.tensor(edge_types, dtype=torch.long)

                edge_index = torch.tensor(edge_indices, dtype=torch.long).contiguous()
                edge_type = torch.tensor(edge_types_tensor, dtype=torch.long)

                homo_data.edge_index = edge_index
                homo_data.edge_type = edge_type


                batches[batch_idx] = {"node_patient_mapping": node_patient_mapping,
                                      "adjacency_global_node_mapping": adjacency_global_node_mapping,
                                      "batch_node_mapping": batch_node_mapping,
                                      "node_batch_mapping": node_batch_mapping,
                                      "adjacency_patient_mapping": adjacency_patient_mapping,
                                      "patient_graph_id_mapping": patient_graph_id_mapping,
                                      "patient_class_mapping": patient_class_mapping,
                                      "data": homo_data,
                                      "raw": {"nodes": nodes, "edges": edges},
                                      "stats": {"num_nodes": len(node_global_mapping),
                                                "num_edge_types": len(edge_type_mapping),
                                                "batch_size": batch_size
                                                }
                                      }
            self.save_batches(batches, temp_file_path)
            return batches

    def add_random_train_test_split(self, homo_data):
        num_samples = homo_data.y.size(0)
        train_indices, test_indices = train_test_split(range(num_samples), test_size=0.2, random_state=42)
        val_indices, test_indices = train_test_split(test_indices, test_size=0.5,
                                                     random_state=42)

        train_mask = torch.zeros(num_samples, dtype=torch.bool)
        val_mask = torch.zeros(num_samples, dtype=torch.bool)
        test_mask = torch.zeros(num_samples, dtype=torch.bool)

        train_mask[train_indices] = 1
        val_mask[val_indices] = 1
        test_mask[test_indices] = 1

        homo_data.train_mask = train_mask
        homo_data.val_mask = val_mask
        homo_data.test_mask = test_mask
        return homo_data

    def add_readout_train_test_split(self, homo_data, nodes, node_batch_mapping, graph_labels):
        patient_positions = range(graph_labels.size(0))

        num_samples = homo_data.y.size(0)
        train_patients, test_patients = train_test_split(patient_positions, test_size=0.2, random_state=42)
        val_patients, test_patients = train_test_split(test_patients, test_size=0.5,
                                                       random_state=42)
        train_mask = torch.zeros(len(patient_positions), dtype=torch.bool)
        val_mask = torch.zeros(len(patient_positions), dtype=torch.bool)
        test_mask = torch.zeros(len(patient_positions), dtype=torch.bool)

        train_mask[train_patients] = 1
        val_mask[val_patients] = 1
        test_mask[test_patients] = 1

        homo_data.train_mask = train_mask
        homo_data.val_mask = val_mask
        homo_data.test_mask = test_mask
        return homo_data


    def add_patient_centric_train_test_split(self, homo_data, nodes, node_batch_mapping):
        patient_positions = []
        for patient_dict in nodes["Patient"]:
            patient_key = patient_dict["key"]
            patient_id = patient_dict["key"].split(':')[1]
            batch_id = node_batch_mapping[patient_id]
            patient_positions.append(batch_id)


        num_samples = homo_data.y.size(0)
        train_patients, test_patients = train_test_split(patient_positions, test_size=0.2, random_state=42)
        val_patients=test_patients
        train_mask = torch.zeros(num_samples, dtype=torch.bool)
        val_mask = torch.zeros(num_samples, dtype=torch.bool)
        test_mask = torch.zeros(num_samples, dtype=torch.bool)

        train_mask[train_patients] = 1
        val_mask[val_patients] = 1
        test_mask[test_patients] = 1

        homo_data.train_mask = train_mask
        homo_data.val_mask = val_mask
        homo_data.test_mask = test_mask
        return homo_data

    import random
    from collections import defaultdict

    def group_by_class(self, json_file_list):
        class_groups = defaultdict(list)
        for filename in json_file_list:
            class_label = filename.split('_')[0]
            class_groups[class_label].append(filename)
        return class_groups

    def group_by_label(self, directory_path, json_file_list, graph_label_key):
        class_groups = defaultdict(list)
        for filename in json_file_list:
            with open(directory_path+"/"+filename, 'r') as file:
                data = json.load(file)

            class_label = data.get("attributes", {}).get(graph_label_key, None)
            class_groups[class_label].append(filename)
        return class_groups

    def reorder_and_balance_batches_depr(self, json_file_list, batch_size):
        class_groups = self.group_by_class(json_file_list)

        total_classes = len(class_groups)
        num_batches = len(json_file_list) // batch_size
        remainder = len(json_file_list) % batch_size

        batches = []

        class_iterators = {class_label: iter(files) for class_label, files in class_groups.items()}

        for batch_idx in range(num_batches):
            batch = []
            for class_label, iterator in class_iterators.items():
                try:
                    batch.append(next(iterator))
                except StopIteration:
                    continue

            while len(batch) < batch_size:
                for class_label, iterator in class_iterators.items():
                    try:
                        batch.append(next(iterator))
                    except StopIteration:
                        continue

            batches.append(batch)

        if remainder > 0:
            remainder_batch = []
            for class_label, iterator in class_iterators.items():
                try:
                    remainder_batch.append(next(iterator))
                except StopIteration:
                    continue
            batches.append(remainder_batch)

        reordered_item_list = [item for batch in batches for item in batch]
        return reordered_item_list

    def reorder_and_balance_batches_grakel(self, json_file_list, group_size, batch_size):
        class_groups = self.group_by_class(json_file_list)

        reordered_list = []
        while any(class_groups.values()):
            for class_label, files in class_groups.items():
                if len(files) >= group_size:
                    reordered_list.extend(files[:group_size])
                    del files[:group_size]
                elif files:
                    reordered_list.extend(files)
                    class_groups[class_label] = []

        return reordered_list

    def group_by_label_then_alternate_classes(self, directory_path, json_file_list, graph_label_key):
        from collections import defaultdict

        label_groups = defaultdict(list)

        for fn in json_file_list:
            with open(f"{directory_path}/{fn}", "r") as f:
                data = json.load(f)
            label = data.get("attributes", {}).get(graph_label_key, None)
            label_groups[label].append(fn)

        for label, files in label_groups.items():
            class_groups = defaultdict(list)
            for fn in files:
                cls = fn.split("_")[0]
                class_groups[cls].append(fn)

            merged = []
            while any(class_groups.values()):
                for cls, cls_files in class_groups.items():
                    if cls_files:
                        merged.append(cls_files.pop(0))

            label_groups[label] = merged

        return label_groups

    def reorder_and_balance_batches_save(self, directory_path, json_file_list, batch_size, graph_label_key):
        if graph_label_key == "class":
            class_groups = self.group_by_class(json_file_list)
        else:
            class_groups = self.group_by_label(directory_path, json_file_list, graph_label_key)


        class_groups = self.group_by_label_then_alternate_classes(directory_path, json_file_list, graph_label_key)

        for group in class_groups:
            print(f"Group '{group}' size: {len(class_groups[group])}")

        reordered_list = []
        for label in class_groups:
            reordered_list.extend(class_groups[label])

        batches = [reordered_list[i:i + batch_size] for i in range(0, len(reordered_list), batch_size)]

        return reordered_list


    def reorder_and_balance_batches(self, directory_path, json_file_list, batch_size, graph_label_key):
        if graph_label_key == "class":
            class_groups = self.group_by_class(json_file_list)
        else:
            class_groups = self.group_by_label(directory_path, json_file_list, graph_label_key)

        for group in class_groups:
            print(f"Group '{group}' size: {len(class_groups[group])}")

        reordered_list = []

        while any(class_groups.values()):
            for class_label, files in class_groups.items():
                if files:
                    reordered_list.append(files.pop(0))

        batches = [reordered_list[i:i + batch_size] for i in range(0, len(reordered_list), batch_size)]

        return reordered_list

    def load_hom_batch_from_json_tree(self, directory_path,
                                  batch_size,
                                  label_codes,
                                  num_features,
                                  temp_file_path=None,
                                  refresh_graph=False,
                                  with_features=None,
                                  super_node=False,
                                  embedding_path='./embeddings/embeddings_dict.pkl',
                                  load_patient_labels=False,
                                  embedding_type="xavier",
                                  graph_label_key = "class",
                                  y_feature = "Condition"):

        batches = self.load_batches(temp_file_path)
        if batches is not None and refresh_graph is False:
            return batches
        else:
            json_file_list = self.list_json_files(directory_path)

            json_file_list = self.reorder_and_balance_batches(directory_path, json_file_list, batch_size, graph_label_key)

            global_node_id = 0
            node_global_mapping = {}
            graph_id = 0
            label_mapping = {code: idx for idx, code in enumerate(label_codes)}
            label_mapping['None'] = -1

            atc_level2_counts = {
                "A": 16,
                "B": 5,
                "C": 10,
                "D": 11,
                "G": 4,
                "H": 5,
                "J": 6,
                "L": 7,
                "M": 6,
                "N": 7,
                "P": 3,
                "R": 7,
                "S": 3,
                "V": 12
            }

            total_levels = sum(atc_level2_counts.values())
            multi_hot_vector = [0] * total_levels

            batches = {}
            for batch_idx in range(0, len(json_file_list), batch_size):
                print(f"start loading batch index {batch_idx}")
                batch_files = json_file_list[batch_idx:batch_idx + batch_size]

                adjacency_global_node_mapping = {}
                batch_node_mapping = {}
                adjacency_patient_mapping = {}
                node_patient_mapping = {}
                test_node_patient_mapping = {}
                patient_graph_id_mapping = {}
                patient_class_mapping = {}
                batch_node_id = 0
                node_batch_mapping = {}
                batch_node_mapping = {}
                node_embeddings_as_signals = torch.zeros(0)

                edges = []
                nodes = {}
                src_indices = []
                dst_indices = []
                edge_types = []
                edge_type_mapping = {}
                edge_type_counter = 0
                homo_data = Data()
                homo_data.y = torch.zeros(0)
                node_labels = torch.zeros(0)
                patient_node_labels = torch.zeros(0)
                graph_labels = torch.zeros(0)

                in_features_tree = {}

                in_features_tree["Condition"] = []
                in_features_tree["Age"] = []
                in_features_tree["Sex"] = []
                in_features_tree["state"] = []
                in_features_tree["total_procedures_performed"] = []
                in_features_tree["avg_day_between_visits"] = []
                in_features_tree["EMER_visits"] = []
                in_features_tree["avg_length_prev_stays"] = []
                in_features_tree["count_prev_stays"] = []
                in_features_tree["organizations_involved"] = []
                in_features_tree["count_diagnostic_report"] = []
                in_features_tree["total_medication_count"] = []
                in_features_tree["total_procedures_performed"] = []
                in_features_tree["encounter_type"] = []
                in_features_tree["duration_stay"] = []
                in_features_tree["prescription_count"] = []
                in_features_tree["servicerequest_count"] = []
                in_features_tree["observation_count"] = []
                in_features_tree["readmission"] = []
                in_features_tree["lace"] = []

                atc_levels = ["A", "B", "C", "D", "G", "H", "J", "L", "M", "N", "P", "R", "S", "V"]
                for level in atc_levels:
                    in_features_tree[f"atc_{level}"] = in_features_tree.get(f"atc_{level}", [])

                if super_node == True:
                    nodes["Patient"] = []


                for adjacency_idx, file_path in enumerate(batch_files):
                    global_node_mapping = {}
                    with open(directory_path + "/" + file_path, 'r') as file:
                        data = json.load(file)

                    patient_ref, score = compute_score_for_patient(data)
                    patient_id, lace = compute_lace_score(data, charlson_score=score)

                    atc_lvl1_set = set()

                    graph_label = data["attributes"][graph_label_key]

                    graph_label_encoded = label_mapping[graph_label]
                    unique_patient_id = data["attributes"]["patient_reference"]
                    unique_patient_id = f"{graph_label}_" + unique_patient_id

                    if super_node == True:
                        if "Patient" not in nodes or unique_patient_id not in nodes["Patient"]:
                            patient_node = {"attributes": {"label": "Patient:" + unique_patient_id,
                                                           "patient_reference": unique_patient_id},
                                            "key": "Patient:" + unique_patient_id}
                            nodes["Patient"].append(patient_node)

                            if unique_patient_id not in global_node_mapping:
                                node_global_mapping[unique_patient_id] = global_node_id
                                global_node_mapping[global_node_id] = unique_patient_id
                                global_node_id += 1

                            node_patient_mapping[unique_patient_id] = unique_patient_id
                            node_batch_mapping[unique_patient_id] = batch_node_id
                            batch_node_mapping[batch_node_id] = unique_patient_id
                            batch_node_id += 1

                            node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                            node_type_label = "Patient"
                            node_type_index = node_types[node_type_label]
                            y = torch.tensor([node_type_index])
                            homo_data.y = torch.cat((homo_data.y, y))
                            node_labels = torch.cat((node_labels, y))

                    for node in data.get('nodes', []):
                        node_type, node_id = node['key'].split(":")
                        if node_type not in nodes:
                            nodes[node_type] = []
                        node["attributes"]["patient_reference"] = unique_patient_id
                        nodes[node_type].append(node)

                        if node_id not in node_global_mapping:
                            node_global_mapping[node_id] = global_node_id
                            global_node_mapping[global_node_id] = node_id
                            global_node_id += 1

                        node_patient_mapping[node_id] = unique_patient_id

                        node_batch_mapping[node_id] = batch_node_id
                        batch_node_mapping[batch_node_id] = node_id
                        batch_node_id += 1

                        node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                        node_type_label = node["attributes"]["label"].split(":")[0]
                        node_type_index = node_types[node_type_label]
                        y = torch.tensor([node_type_index])
                        homo_data.y = torch.cat((homo_data.y, y))
                        node_labels = torch.cat((node_labels, y))

                        if 'attributes' in node and 'icd' in node['attributes']:
                            icd_label = node['attributes']['icd']
                            icd_label_mapped = torch.tensor([label_mapping[icd_label]])
                            patient_node_labels = torch.cat((patient_node_labels, icd_label_mapped))
                        else:
                            patient_node_labels = torch.cat((patient_node_labels, torch.tensor([-1])))

                        if super_node == True:
                            edge_label = "is-a"
                            src_idx = node_batch_mapping[unique_patient_id]
                            dst_idx = node_batch_mapping[node_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                            src_idx = node_batch_mapping[node_id]
                            dst_idx = node_batch_mapping[unique_patient_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                            if "atc" in node["attributes"]:
                                [atc_code_lvl1, atc_code_lvl2] = [node["attributes"]["atc"][:1], node["attributes"]["atc"][:3]]

                                if len(atc_code_lvl2) == 3:
                                    atc_lvl1_set.add(atc_code_lvl1)

                    graph_labels = torch.cat((graph_labels, torch.tensor([graph_label_encoded])))
                    adjacency_global_node_mapping[adjacency_idx] = global_node_mapping
                    adjacency_patient_mapping[adjacency_idx] = unique_patient_id

                    patient_graph_id_mapping[unique_patient_id] = graph_id
                    patient_class_mapping[unique_patient_id] = graph_label
                    graph_id = graph_id + 1

                    for edge in data.get('edges', []):
                        source_type, source_id = edge['source'].split(":")
                        target_type, target_id = edge['target'].split(":")
                        edge_label = edge['attributes'].get('label', '')

                        src_idx = node_batch_mapping[source_id]
                        dst_idx = node_batch_mapping[target_id]

                        src_indices.append(int(src_idx))
                        dst_indices.append(int(dst_idx))

                        if edge_label not in edge_type_mapping:
                            edge_type_mapping[edge_label] = edge_type_counter
                            edge_type_counter += 1

                        edge_types.append(edge_type_mapping[edge_label])


                    in_features_tree["Condition"].append(data["attributes"]["class"])
                    in_features_tree["Age"].append(data["attributes"]["demographics"]["Age"])
                    in_features_tree["Sex"].append(data["attributes"]["demographics"]["Sex"])
                    in_features_tree["state"].append(data["attributes"]["demographics"]["State"])

                    in_features_tree["total_procedures_performed"].append(data["attributes"]["prior_utilization"]["total_procedures_performed"])
                    in_features_tree["avg_day_between_visits"].append(data["attributes"]["prior_utilization"]["avg_day_between_visits"])
                    in_features_tree["EMER_visits"].append(data["attributes"]["prior_utilization"]["EMER_visits"])
                    in_features_tree["avg_length_prev_stays"].append(data["attributes"]["prior_utilization"]["avg_length_prev_stays"])
                    in_features_tree["count_prev_stays"].append(data["attributes"]["prior_utilization"]["count_prev_stays"])
                    in_features_tree["organizations_involved"].append(data["attributes"]["prior_utilization"]["organizations_involved"])
                    in_features_tree["count_diagnostic_report"].append(data["attributes"]["prior_utilization"]["count_diagnostic_report"])
                    in_features_tree["total_medication_count"].append(data["attributes"]["prior_utilization"]["total_medication_count"])

                    in_features_tree["encounter_type"].append(data["attributes"]["stay"]["encounter_type"])
                    in_features_tree["duration_stay"].append(data["attributes"]["stay"]["duration_stay"])

                    in_features_tree["prescription_count"].append(data["attributes"]["stay"]["medication_count"])

                    in_features_tree["servicerequest_count"].append(data["attributes"]["stay"]["servicerequest_count"])

                    in_features_tree["observation_count"].append(data["attributes"]["stay"]["observation_count"])

                    in_features_tree["readmission"].append(data["attributes"]["stay"]["readmission"])
                    in_features_tree["lace"].append(lace)


                    for lvl1_code in atc_levels:
                            if lvl1_code in atc_lvl1_set:
                                in_features_tree[f"atc_{lvl1_code}"].append("Yes")
                            else:
                                in_features_tree[f"atc_{lvl1_code}"].append("No")


                if load_patient_labels == True:
                    if super_node == True:
                        homo_data = self.add_patient_centric_train_test_split(homo_data, nodes, node_batch_mapping)
                    elif super_node == False:
                        homo_data = self.add_readout_train_test_split(homo_data, nodes, node_batch_mapping, graph_labels)
                else:
                    homo_data = self.add_random_train_test_split(homo_data)

                if with_features:
                    if embedding_type == "xavier":
                        embeddings = self.initialize_homo_node_xavier(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)
                    elif embedding_type == "translational":
                        embeddings = self.initialize_homo_node_embeddings(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)
                    elif embedding_type == "bfarm":
                        embeddings = self.initialize_hom_bfarm_embeddings(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)

                    homo_data.x = embeddings
                    node_embeddings_as_signals = embeddings

                edge_indices = torch.tensor([src_indices, dst_indices], dtype=torch.long)
                edge_types_tensor = torch.tensor(edge_types, dtype=torch.long)


                edge_index = edge_indices.clone().detach().to(torch.long).contiguous()
                edge_type = edge_types_tensor.clone().detach().to(torch.long)

                homo_data.edge_index = edge_index
                homo_data.edge_type = edge_type


                df = pd.DataFrame(in_features_tree)
                df, mappings = self.encode_categorical_features(df)

                df_lace = df[["lace"]]
                df = df.drop("lace", axis=1, errors='ignore')

                X_tree = df.drop(y_feature, axis=1)
                y_tree = df[y_feature]

                X_train_tree, X_test_tree, y_train_tree, y_test_tree = train_test_split(
                    X_tree, y_tree, test_size=0.2, random_state=42
                )

                X_train_tree, X_val_tree, y_train_tree, y_val_tree = train_test_split(
                    X_train_tree, y_train_tree, test_size=0.25, random_state=42
                )

                lace_data = {
                    "X_train": df_lace.loc[X_train_tree.index],
                    "y_train": y_train_tree.loc[X_train_tree.index],
                    "X_val": df_lace.loc[X_val_tree.index],
                    "y_val": y_val_tree.loc[X_val_tree.index],
                    "X_test": df_lace.loc[X_test_tree.index],
                    "y_test": y_test_tree.loc[X_test_tree.index]
                }

                tree_data = {
                    "X_train": X_train_tree,
                    "y_train": y_train_tree,
                    "X_val": X_val_tree,
                    "y_val": y_val_tree,
                    "X_test": X_test_tree,
                    "y_test": y_test_tree
                }

                batch = {"node_patient_mapping": node_patient_mapping,
                                      "adjacency_global_node_mapping": adjacency_global_node_mapping,
                                      "batch_node_mapping": batch_node_mapping,
                                      "node_batch_mapping": node_batch_mapping,
                                      "adjacency_patient_mapping": adjacency_patient_mapping,
                                      "patient_graph_id_mapping": patient_graph_id_mapping,
                                      "patient_class_mapping": patient_class_mapping,
                                      "data": homo_data,
                                      "node_labels": node_labels,
                                      "patient_node_labels": patient_node_labels,
                                      "graph_labels": graph_labels,
                                      "node_embeddings_as_signals": node_embeddings_as_signals,
                                      "raw": {"nodes": nodes, "edges": edges},
                                      "stats": {"num_nodes": len(node_global_mapping),
                                                "num_edge_types": len(edge_type_mapping),
                                                "batch_size": batch_size,
                                                "num_node_types": len(torch.unique(homo_data.y))
                                                },
                                      "in_features_tree": in_features_tree,
                                      "tree_data": tree_data,
                                      "lace_data": lace_data
                                      }
                batches[batch_idx] = batch


            self.save_batches(batches, temp_file_path)
            return batches


    def generate_mapping(self, df, column):
        df[column] = df[column].fillna("Missing")
        unique_values = df[column].unique()
        sorted_unique_values = sorted(unique_values, key=lambda x: (x == 'Missing', x))
        mapping = {val: idx for idx, val in enumerate(sorted_unique_values)}
        return mapping

    def apply_mapping(self, df, column, mapping):
        df[column] = df[column].map(mapping)

    def encode_categorical_features(self, df):

        mappings = {}
        for column in df.select_dtypes(include=['object', 'category']).columns:
            mapping = self.generate_mapping(df, column)
            self.apply_mapping(df, column, mapping)
            mappings[column] = mapping
        return df, mappings


    def load_homo_batch_from_json(self, directory_path,
                                  batch_size,
                                  label_codes,
                                  num_features,
                                  temp_file_path=None,
                                  refresh_graph=False,
                                  with_features=None,
                                  super_node=False,
                                  embedding_path='./embeddings/embeddings_dict.pkl',
                                  load_patient_labels=False,
                                  embedding_type="xavier",
                                  graph_label_key = "class",
                                  context_drop = None):

        batches = self.load_batches(temp_file_path)
        if batches is not None and refresh_graph is False:
            return batches
        else:
            json_file_list = self.list_json_files(directory_path)

            json_file_list = self.reorder_and_balance_batches(directory_path, json_file_list, batch_size, graph_label_key)

            global_node_id = 0
            node_global_mapping = {}
            graph_id = 0
            label_mapping = {code: idx for idx, code in enumerate(label_codes)}
            label_mapping['None'] = -1

            batches = {}
            for batch_idx in range(0, len(json_file_list), batch_size):
                print(f"start loading batch index {batch_idx}")
                batch_files = json_file_list[batch_idx:batch_idx + batch_size]

                adjacency_global_node_mapping = {}
                batch_node_mapping = {}
                adjacency_patient_mapping = {}
                node_patient_mapping = {}
                test_node_patient_mapping = {}
                patient_graph_id_mapping = {}
                patient_class_mapping = {}
                batch_node_id = 0
                node_batch_mapping = {}
                typed_batch_mapping = {}
                batch_node_mapping = {}
                batch_key_mapping = {}
                node_embeddings_as_signals = torch.zeros(0)
                lace_map = {}

                edges = []
                nodes = {}
                src_indices = []
                dst_indices = []
                edge_types = []
                edge_type_mapping = {}
                edge_type_counter = 0
                homo_data = Data()
                homo_data.y = torch.zeros(0)
                node_labels = torch.zeros(0)
                patient_node_labels = torch.zeros(0)
                graph_labels = torch.zeros(0)

                additional_features = {}
                additional_features["lace"]  = []
                in_features_tree = {}
                in_features_tree["Condition"] = []
                in_features_tree["Age"] = []
                in_features_tree["Sex"] = []
                in_features_tree["state"] = []

                in_features_tree["total_procedures_performed"] = []
                in_features_tree["avg_day_between_visits"] = []
                in_features_tree["EMER_visits"] = []
                in_features_tree["avg_length_prev_stays"] = []
                in_features_tree["count_prev_stays"] = []
                in_features_tree["organizations_involved"] = []
                in_features_tree["count_diagnostic_report"] = []
                in_features_tree["total_medication_count"] = []
                in_features_tree["total_procedures_performed"] = []

                in_features_tree["encounter_type"] = []
                in_features_tree["duration_stay"] = []
                in_features_tree["prescription_count"] = []
                in_features_tree["servicerequest_count"] = []
                in_features_tree["observation_count"] = []
                in_features_tree["readmission"] = []

                if super_node == True:
                    nodes["Patient"] = []


                for adjacency_idx, file_path in enumerate(batch_files):
                    global_node_mapping = {}
                    with open(directory_path + "/" + file_path, 'r') as file:
                        data = json.load(file)


                    patient_ref, score = compute_score_for_patient(data)
                    patient_id, lace = compute_lace_score(data, charlson_score=score)
                    lace_map[patient_id] = lace

                    graph_label = data["attributes"][graph_label_key]

                    graph_label_encoded = label_mapping[graph_label]

                    unique_patient_id = data["attributes"]["patient_reference"]
                    unique_patient_id = f"{graph_label}_" + unique_patient_id

                    if super_node == True:
                        if "Patient" not in nodes or unique_patient_id not in nodes["Patient"]:
                            patient_node = {"attributes": {"label": "Patient:" + unique_patient_id,
                                                           "patient_reference": unique_patient_id},
                                            "key": "Patient:" + unique_patient_id}
                            nodes["Patient"].append(patient_node)

                            if unique_patient_id not in global_node_mapping:
                                node_global_mapping[unique_patient_id] = global_node_id
                                global_node_mapping[global_node_id] = unique_patient_id
                                global_node_id += 1

                            node_patient_mapping[unique_patient_id] = unique_patient_id
                            node_batch_mapping[unique_patient_id] = batch_node_id
                            batch_node_mapping[batch_node_id] = unique_patient_id
                            batch_node_id += 1

                            node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                            node_type_label = "Patient"
                            node_type_index = node_types[node_type_label]
                            y = torch.tensor([node_type_index])
                            homo_data.y = torch.cat((homo_data.y, y))
                            node_labels = torch.cat((node_labels, y))

                    for node in data.get('nodes', []):
                        node_type, node_id = node['key'].split(":")
                        if node_type not in nodes:
                            nodes[node_type] = []
                        node["attributes"]["patient_reference"] = unique_patient_id
                        nodes[node_type].append(node)

                        if node_id not in node_global_mapping:
                            node_global_mapping[node_id] = global_node_id
                            global_node_mapping[global_node_id] = node_id
                            global_node_id += 1

                        node_patient_mapping[node_id] = unique_patient_id

                        node_batch_mapping[node_id] = batch_node_id
                        typed_batch_mapping[f"{node_type}:{node_id}"] = batch_node_id
                        batch_node_mapping[batch_node_id] = node_id
                        batch_key_mapping[batch_node_id] = f"{node_type}:{node_id}"
                        batch_node_id += 1

                        node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                        node_type_label = node["attributes"]["label"].split(":")[0]
                        node_type_index = node_types[node_type_label]
                        y = torch.tensor([node_type_index])
                        homo_data.y = torch.cat((homo_data.y, y))
                        node_labels = torch.cat((node_labels, y))

                        label_key = 'readmission'
                        if 'attributes' in node and label_key in node['attributes']:
                            icd_label = node['attributes'][label_key]
                            icd_label_mapped = torch.tensor([label_mapping[icd_label]])
                            patient_node_labels = torch.cat((patient_node_labels, icd_label_mapped))
                        else:
                            patient_node_labels = torch.cat((patient_node_labels, torch.tensor([graph_id])))


                        if super_node == True:
                            edge_label = "is-a"
                            src_idx = node_batch_mapping[unique_patient_id]
                            dst_idx = node_batch_mapping[node_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                            src_idx = node_batch_mapping[node_id]
                            dst_idx = node_batch_mapping[unique_patient_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                    graph_labels = torch.cat((graph_labels, torch.tensor([graph_label_encoded])))
                    adjacency_global_node_mapping[adjacency_idx] = global_node_mapping
                    adjacency_patient_mapping[adjacency_idx] = unique_patient_id

                    patient_graph_id_mapping[unique_patient_id] = graph_id
                    patient_class_mapping[unique_patient_id] = graph_label
                    graph_id = graph_id + 1

                    for edge in data.get('edges', []):
                        source_type, source_id = edge['source'].split(":")
                        target_type, target_id = edge['target'].split(":")
                        edge_label = edge['attributes'].get('label', '')

                        src_idx = typed_batch_mapping[edge['source']]
                        dst_idx = typed_batch_mapping[edge['target']]

                        src_indices.append(int(src_idx))
                        dst_indices.append(int(dst_idx))

                        if edge_label not in edge_type_mapping:
                            edge_type_mapping[edge_label] = edge_type_counter
                            edge_type_counter += 1

                        edge_types.append(edge_type_mapping[edge_label])


                    in_features_tree["Condition"].append(data["attributes"]["class"])
                    if "demographics" in data["attributes"]:
                        in_features_tree["Age"].append(data["attributes"]["demographics"]["Age"])
                        in_features_tree["Sex"].append(data["attributes"]["demographics"]["Sex"])
                        in_features_tree["state"].append(data["attributes"]["demographics"]["State"])

                    if "prior_utilization" in data["attributes"]:
                        in_features_tree["total_procedures_performed"].append(data["attributes"]["prior_utilization"]["total_procedures_performed"])
                        in_features_tree["avg_day_between_visits"].append(data["attributes"]["prior_utilization"]["avg_day_between_visits"])
                        in_features_tree["EMER_visits"].append(data["attributes"]["prior_utilization"]["EMER_visits"])
                        in_features_tree["avg_length_prev_stays"].append(data["attributes"]["prior_utilization"]["avg_length_prev_stays"])
                        in_features_tree["count_prev_stays"].append(data["attributes"]["prior_utilization"]["count_prev_stays"])
                        in_features_tree["organizations_involved"].append(data["attributes"]["prior_utilization"]["organizations_involved"])
                        in_features_tree["count_diagnostic_report"].append(data["attributes"]["prior_utilization"]["count_diagnostic_report"])
                        in_features_tree["total_medication_count"].append(data["attributes"]["prior_utilization"]["total_medication_count"])

                    if "stay" in data["attributes"]:
                        in_features_tree["encounter_type"].append(data["attributes"]["stay"]["encounter_type"])
                        in_features_tree["duration_stay"].append(data["attributes"]["stay"]["duration_stay"])
                        in_features_tree["prescription_count"].append(data["attributes"]["stay"]["medication_count"])
                        in_features_tree["servicerequest_count"].append(data["attributes"]["stay"]["servicerequest_count"])
                        in_features_tree["observation_count"].append(data["attributes"]["stay"]["observation_count"])
                        in_features_tree["readmission"].append(data["attributes"]["stay"]["readmission"])

                        additional_features["lace"].append(lace)


                if load_patient_labels == True:
                    if super_node == True:
                        homo_data = self.add_patient_centric_train_test_split(homo_data, nodes, node_batch_mapping)
                    elif super_node == False:

                        homo_data = self.add_readout_train_test_split(homo_data, nodes, node_batch_mapping, graph_labels)
                else:
                    homo_data = self.add_random_train_test_split(homo_data)

                if with_features:
                    if embedding_type == "xavier":
                        embeddings = self.initialize_homo_node_xavier(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)
                    elif embedding_type == "translational":
                        embeddings = self.initialize_homo_node_embeddings(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)
                    elif embedding_type == "bfarm":
                        embeddings = self.initialize_hom_bfarm_embeddings(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)

                    homo_data.x = embeddings
                    node_embeddings_as_signals = embeddings

                edge_indices = torch.tensor([src_indices, dst_indices], dtype=torch.long)
                edge_types_tensor = torch.tensor(edge_types, dtype=torch.long)


                edge_index = edge_indices.clone().detach().to(torch.long).contiguous()
                edge_type = edge_types_tensor.clone().detach().to(torch.long)


                homo_data.edge_index = edge_index
                homo_data.edge_type = edge_type


                if context_drop is not None:
                    for context_to_drop in context_drop:
                        if context_to_drop in in_features_tree:
                            del in_features_tree[context_to_drop]

                if context_drop != "all":
                    context_features = pd.DataFrame(in_features_tree)
                    context_features, context_features_mappings = self.encode_categorical_features(context_features)

                    context_features_unscaled = context_features.copy()

                    context_features_tensor = torch.tensor(context_features.values, dtype=torch.float32)
                    scaler = StandardScaler()
                    context_features_tensor = scaler.fit_transform(context_features_tensor.numpy())
                    context_features = torch.tensor(context_features_tensor, dtype=torch.float32)
                    self.context_scaler = scaler

                if context_drop == "all":
                    context_features = None
                    context_features_mappings = None


                batch = {"node_patient_mapping": node_patient_mapping,
                                      "adjacency_global_node_mapping": adjacency_global_node_mapping,
                                      "batch_node_mapping": batch_node_mapping,
                                      "node_batch_mapping": node_batch_mapping,
                                      "batch_key_mapping": batch_key_mapping,
                                      "adjacency_patient_mapping": adjacency_patient_mapping,
                                      "patient_graph_id_mapping": patient_graph_id_mapping,
                                      "patient_class_mapping": patient_class_mapping,
                                      "data": homo_data,
                                      "node_labels": node_labels,
                                      "patient_node_labels": patient_node_labels,
                                      "graph_labels": graph_labels,
                                      "node_embeddings_as_signals": node_embeddings_as_signals,
                                      "raw": {"nodes": nodes, "edges": edges},
                                      "stats": {"num_nodes": len(node_global_mapping),
                                                "num_edge_types": len(edge_type_mapping),
                                                "batch_size": batch_size,
                                                "num_node_types": len(torch.unique(homo_data.y))
                                                },
                                      "context_features": {
                                          "context_features": context_features,
                                          "mappings": context_features_mappings,
                                          "context_features_unscaled": context_features_unscaled
                                      },
                                        "lace": lace_map,
                                        "additional_features": additional_features,
                                        "Condition": in_features_tree["Condition"]
                                      }

                batches[batch_idx] = batch

            self.save_batches(batches, temp_file_path)
            return batches

    def initialize_precalculated_hetero_node_embeddings(self, node_type, node_list, node_types, num_features,
                                                        embedding_path):
        num_nodes_per_type = len(node_list)

        one_hot_vectors = torch.zeros((num_nodes_per_type, num_features))
        for i, label in enumerate(node_list):
            index = node_types[node_type]
            one_hot_vectors[i, index] = 1

        with open(embedding_path, 'rb') as f:
            embeddings_dict_loaded = pickle.load(f)

        embeddings = torch.rand((num_nodes_per_type, num_features),
                                dtype=torch.float) + one_hot_vectors

        init.xavier_uniform_(embeddings)

        for idx, node in enumerate(node_list):
            node_id = node["key"].split(":")[1]
            if node_id in embeddings_dict_loaded:
                precalculated_embedding = torch.tensor(embeddings_dict_loaded[node_id])
                embeddings[idx, :] = precalculated_embedding
            else:
                print(f"embedding for {node_id} not found")
        return embeddings

    def initialize_random_hetero_node_embeddings(self, node_type, node_list, node_types, num_features, embedding_path):
        num_nodes_per_type = len(node_list)

        one_hot_vectors = torch.zeros((num_nodes_per_type, num_features))

        for i, label in enumerate(node_list):
            index = node_types[node_type]
            one_hot_vectors[i, index] = 1

        embeddings = torch.rand((num_nodes_per_type, num_features),
                                dtype=torch.float) + one_hot_vectors

        return embeddings

    def initialize_positional_hetero_node_embeddings(self, node_type, node_list, node_types, num_features,
                                                     embedding_path):
        num_nodes_per_type = len(node_list)

        embeddings = torch.rand((num_nodes_per_type, num_features), dtype=torch.float)

        position_encoding = torch.zeros((num_nodes_per_type, num_features))

        for i in range(num_nodes_per_type):
            for j in range(0, num_features, 2):
                position_encoding[i, j] = math.sin(i / (10000 ** (j / num_features)))
                if j + 1 < num_features:
                    position_encoding[i, j + 1] = math.cos(i / (10000 ** (j / num_features)))

        embeddings += position_encoding

        return embeddings

    def initialize_homo_node_xavier(self, nodes, batch_node_id_mapping, num_features, embedding_path):
        num_nodes_ttl = 0

        if embedding_path is not None:
            with open(embedding_path, 'rb') as f:
                embeddings_dict_loaded = pickle.load(f)
        else:
            embeddings_dict_loaded = None

        for node_type, node_list in nodes.items():
            num_nodes_ttl += len(node_list)

        embeddings = torch.ones((num_nodes_ttl, num_features),
                                dtype=torch.float)
        init.xavier_uniform_(embeddings)

        return embeddings

    def initialize_het_bfarm_embeddings(self, node_list, batch_node_id_mapping, num_features, embedding_dict):

        gb_to_icd10gm = {
            "GB01": "R26.8",
            "GB02": "L89.9",
            "GB03": "E46",
            "GB04": "R32",
            "GB05": "Z74.1",
            "GB06": "F09",
            "GB07": "R47.0",
            "GB08": "G47.9",
            "GB09": "R06.0",
            "GB10": "R52",
            "GB11": "R68.8",
            "GB00": "Z74.9",
            "R26.9": "R26.8",

            "CHK01": "R26.8",
            "CHK02": "L89.9",
            "CHK03": "E46",
            "CHK04": "R32",
            "CHK05": "Z74.1",
            "CHK06": "F09",
            "CHK07": "R47.0",
            "CHK08": "G47.9",
            "CHK09": "R06.0",
            "CHK10": "R52",
            "CHK11": "R68.8",
            "CHK00": "Z74.9",
        }

        num_nodes_ttl = 0

        embedding_types = list(embedding_dict.keys())
        embeddings_dict_loaded = {}

        if embedding_dict is not None:
            for key in embedding_dict.keys():
                embedding_path = embedding_dict[key]
                with open(embedding_path, 'rb') as f:
                    embeddings_dict_loaded[key] = pickle.load(f)
        else:
            embeddings_dict_loaded = None

        num_nodes_ttl += len(node_list)

        embeddings = torch.ones((num_nodes_ttl, num_features),
                                dtype=torch.float)
        init.xavier_uniform_(embeddings)

        loaded_count = 0
        random_count = 0

        for idx, node in enumerate(node_list):
            node_type = node["key"].split(":")[0]
            node_id = node["key"].split(":")[1]
            if node_type in embedding_types:

                if "code" in node["attributes"]:
                    code = node["attributes"]["code"]
                else:
                    code = node["attributes"]["atc"]

                if code in gb_to_icd10gm.keys():
                    code = gb_to_icd10gm[code]

                if embeddings_dict_loaded[node_type] is not None:
                    if code in embeddings_dict_loaded[node_type].keys():
                        code = code
                    else:
                        if node_type in ["ATC"]:
                            code = code
                        else:
                            trimmed_code = code[:-1]
                            if trimmed_code in embeddings_dict_loaded[node_type].keys():
                                code = trimmed_code
                            else:
                                for key in embeddings_dict_loaded[node_type].keys():
                                    if key[:-1] == code or code[:-1] == key:
                                        code = key
                                        break

                                trimmed_code = trimmed_code[:-1]
                                if trimmed_code in embeddings_dict_loaded[node_type].keys():
                                    code = trimmed_code
                                else:
                                    trimmed_code = trimmed_code[:-1]
                                    if trimmed_code in embeddings_dict_loaded[node_type].keys():
                                        code = trimmed_code

                    if code in embeddings_dict_loaded[node_type]:
                        precalculated_embedding = torch.tensor(embeddings_dict_loaded[node_type][code])
                        if idx > len(embeddings):
                            continue
                        overwritten_dims = len(precalculated_embedding)
                        embeddings[idx, :overwritten_dims] = precalculated_embedding
                        loaded_count += 1
                    else:
                        print(f"embedding for {node_id} not found. Generate Vector, {node_type} Code missing: {code}")
                        zero_embedding = torch.empty((1, num_features), dtype=torch.float)
                        init.xavier_uniform_(zero_embedding)
                        embeddings[idx, :] = zero_embedding
                        random_count += 1
            else:
                zero_embedding = torch.empty((1, num_features), dtype=torch.float)
                init.xavier_uniform_(zero_embedding)
                embeddings[idx, :] = zero_embedding
        return embeddings


    def initialize_hom_bfarm_embeddings(self, nodes, batch_node_id_mapping, num_features, embedding_dict):

        gb_to_icd10gm = {
            "GB01": "R26.9",
            "GB02": "L89.9",
            "GB03": "E46",
            "GB04": "R32",
            "GB05": "Z74.1",
            "GB06": "F09",
            "GB07": "R47.0",
            "GB08": "G47.9",
            "GB09": "R06.0",
            "GB10": "R52",
            "GB11": "R68.8",
            "GB00": "Z74.9",
            "R26.9": "R26.8",

            "CHK01": "R26.9",
            "CHK02": "L89.9",
            "CHK03": "E46",
            "CHK04": "R32",
            "CHK05": "Z74.1",
            "CHK06": "F09",
            "CHK07": "R47.0",
            "CHK08": "G47.9",
            "CHK09": "R06.0",
            "CHK10": "R52",
            "CHK11": "R68.8",
            "CHK00": "Z74.9",
        }

        num_nodes_ttl = 0

        embedding_types = list(embedding_dict.keys())
        embeddings_dict_loaded = {}

        if embedding_dict is not None:
            for key in embedding_dict.keys():
                embedding_path = embedding_dict[key]
                with open(embedding_path, 'rb') as f:
                    embeddings_dict_loaded[key] = pickle.load(f)
        else:
            embeddings_dict_loaded = None

        for node_type, node_list in nodes.items():
            num_nodes_ttl += len(node_list)

        embeddings = torch.ones((num_nodes_ttl, num_features),
                                dtype=torch.float)
        init.xavier_uniform_(embeddings)

        loaded_count = 0
        random_count = 0

        for node_type, node_list in nodes.items():
            for node in node_list:
                node_type = node["key"].split(":")[0]
                node_id = node["key"].split(":")[1]
                if node_type in embedding_types:

                    if "code" in node["attributes"]:
                        code = node["attributes"]["code"]
                    else:
                        code = node["attributes"]["atc"]

                    if code in gb_to_icd10gm.keys():
                        code = gb_to_icd10gm[code]

                    if embeddings_dict_loaded[node_type] is not None:
                        if code in embeddings_dict_loaded[node_type].keys():
                            code = code
                        else:
                            if node_type in ["ATC"]:
                                code = code
                            else:
                                trimmed_code = code[:-1]
                                if trimmed_code in embeddings_dict_loaded[node_type].keys():
                                    code = trimmed_code
                                else:
                                    for key in embeddings_dict_loaded[node_type].keys():
                                        if key[:-1] == code or code[:-1] == key:
                                            code = key
                                            break

                        if code in embeddings_dict_loaded[node_type]:
                            precalculated_embedding = torch.tensor(embeddings_dict_loaded[node_type][code])
                            idx = batch_node_id_mapping[node_id]
                            if idx > len(embeddings):
                                continue
                            overwritten_dims = len(precalculated_embedding)
                            embeddings[idx, :overwritten_dims] = precalculated_embedding
                            loaded_count += 1
                        else:
                            print(f"embedding for {node_id} not found. Generate Vector, {node_type} Code missing: {code}")
                            zero_embedding = torch.empty((1, num_features), dtype=torch.float)
                            init.xavier_uniform_(zero_embedding)
                            idx = batch_node_id_mapping[node_id]
                            embeddings[idx, :] = zero_embedding
                            random_count += 1
                else:
                    zero_embedding = torch.empty((1, num_features), dtype=torch.float)
                    init.xavier_uniform_(zero_embedding)
                    idx = batch_node_id_mapping[node_id]
                    embeddings[idx, :] = zero_embedding
        return embeddings


    def initialize_homo_node_embeddings(self, nodes, batch_node_id_mapping, num_features, embedding_path):
        num_nodes_ttl = 0

        if embedding_path is not None:
            with open(embedding_path, 'rb') as f:
                embeddings_dict_loaded = pickle.load(f)
        else:
            embeddings_dict_loaded = None

        for node_type, node_list in nodes.items():
            num_nodes_ttl += len(node_list)

        embeddings = torch.ones((num_nodes_ttl, num_features),
                                dtype=torch.float)
        init.xavier_uniform_(embeddings)

        for node_type, node_list in nodes.items():
            for node in node_list:
                node_id = node["key"].split(":")[1]
                if embeddings_dict_loaded is not None:
                    if node_id in embeddings_dict_loaded:
                        precalculated_embedding = torch.tensor(embeddings_dict_loaded[node_id])
                        idx = batch_node_id_mapping[node_id]
                        if idx > len(embeddings):
                            continue
                        embeddings[idx, :] = precalculated_embedding
                else:
                    print(f"embedding for {node_id} not found. Generate Vector")

                    zero_embedding = torch.empty((1, num_features), dtype=torch.float)
                    init.xavier_uniform_(zero_embedding)


                    idx = batch_node_id_mapping[node_id]
                    embeddings[idx, :] = zero_embedding
        return embeddings

    def initialize_homo_node_embeddings_grakel(self, nodes, batch_node_id_mapping, num_features, embedding_path):
        num_nodes_ttl = 0

        if embedding_path is not None:
            with open(embedding_path, 'rb') as f:
                embeddings_dict_loaded = pickle.load(f)
        else:
            embeddings_dict_loaded = None

        for node_type, node_list in nodes.items():
            num_nodes_ttl += len(node_list)

        embeddings = torch.zeros((num_nodes_ttl, num_features),
                                dtype=torch.float)


        from src.configurations.hetero_graph_config import hetero_graph_config
        graph_config = hetero_graph_config()

        embeddings[:, :len(graph_config.node_types)] = 0

        node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
        i = 0
        for node_type, node_list in nodes.items():
            for label_data in node_list:
                label = label_data["attributes"]["label"].split(":")[0]
                if label in graph_config.node_types:
                    index = graph_config.node_types[label]
                else:
                    index = graph_config.node_types["None"]
                score = embeddings[i, index]
                embeddings[i, index] = 1

                index = len(graph_config.node_types)+1
                score = embeddings[i, index]
                positionalencoding = 0
                embeddings[i, index] = score + positionalencoding
                i = i+1

        return embeddings

    def get_edge_data(self, edges, data):
        for edge in data.get('edges', []):
            source_type, source_id = edge['source'].split(":")
            target_type, target_id = edge['target'].split(":")
            edge_label = edge['attributes'].get('label', '')
            edges.append((source_type, source_id, target_type, target_id, edge_label))
        return edges

    def get_hetero_labels(self, hetero_data, graph_label_idx, graph_labels):

        hetero_data.y = torch.cat((hetero_data.y, torch.tensor([graph_label_idx])))
        graph_labels = torch.cat((graph_labels, torch.tensor([graph_label_idx])))

        return hetero_data, graph_labels


    def save_metadata(self, num_batches, metadata_path, parameters=[]):
        batch_files = [f"batch_{i}.pkl" for i in range(num_batches)]
        metadata = {"num_batches": num_batches, "batch_files": batch_files, "parameters": parameters}
        with open(self.metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        print(f"Saved metadata to {metadata_path}")

    def load_metadata(self):
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r') as f:
                return json.load(f)
        return None

    def save_batch_individually(batch, batch_idx, save_directory):
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)

        batch_file = os.path.join(save_directory, f"batch_{batch_idx}.pkl")

        with open(batch_file, 'wb') as f:
            pickle.dump(batch, f)

        print(f"Saved batch {batch_idx} to {batch_file}")

    def save_batches(self, batches, file_path):
        if file_path is None:
            print("No file path provided. Returning None.")
            return None

        directory = os.path.dirname(file_path)

        if os.path.exists(directory):
            with open(file_path, 'wb') as f:
                pickle.dump(batches, f)
            print(f"Saved batches to {file_path}")

    def load_batches(self, file_path):
        if file_path is None:
            print("No file path provided. Returning None.")
            return None

        if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                batches = pickle.load(f)
            print(f"Loaded batches from {file_path}")
            return batches
        else:
            print(f"File does not exist at {file_path}. Returning None.")
            return None

    def k_fold_split_dict_batches(self, batches, test_percentage=0.2, k=5, group_name="", seed=42, fold_idx=-1):
        train_batches, test_batches = self.split_dict_drop_classes(batches, test_percentage=test_percentage, seed=seed)

        train_keys = list(train_batches.keys())
        kf = KFold(n_splits=k, shuffle=False)

        k_fold_splits = []

        for train_idx, val_idx in kf.split(train_keys):
            train_keys_subset = [train_keys[key] for key in train_idx]
            val_keys_subset = [train_keys[key] for key in val_idx]

            train_subset = {key: train_batches[key] for key in train_keys_subset}
            val_subset = {key: train_batches[key] for key in val_keys_subset}

            k_fold_splits.append((train_subset, val_subset))

        current_time = datetime.now()
        time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")

        with open(f"tmp/test_batches_{group_name}_{time_str}_{time.time()}.pkl", "wb") as f:
            pickle.dump(test_batches, f)

        fold = k_fold_splits[fold_idx]
        train_batches = fold[0]
        val_batches = fold[1]
        with open(f"tmp/train_batches_{group_name}_{time_str}_{time.time()}.pkl", "wb") as f:
            pickle.dump(train_batches, f)
        with open(f"tmp/val_batches_{group_name}_{time_str}_{time.time()}.pkl", "wb") as f:
            pickle.dump(val_batches, f)

        return test_batches, k_fold_splits

    def split_dict_drop_classes(self, input_dict, test_percentage, seed=42):
        input_dict_copy = input_dict.copy()
        if not 0.0 <= test_percentage <= 1.0:
            raise ValueError("test_percentage must be a float between 0.0 and 1.0")

        num_test_items = int(len(input_dict_copy) * test_percentage)

        valid_keys = []
        keys_to_remove = []

        for key, value in input_dict_copy.items():
            graph_labels = value['graph_labels']
            zero_ratio = torch.sum(graph_labels == 0).item() / len(graph_labels)
            if zero_ratio <= 0.7:
                valid_keys.append(key)
            else:
                keys_to_remove.append(key)


        for key in keys_to_remove:
            if key in input_dict_copy:
                del input_dict_copy[key]

        keys = [key for key in valid_keys if key != 0]

        if num_test_items > len(keys):
            num_test_items = len(keys)-1

        random.seed(seed)

        test_keys = random.sample(keys, num_test_items)


        test_dict = {key: input_dict_copy.pop(key) for key in test_keys}
        train_dict = input_dict_copy


        from collections import Counter
        for batch_key, batch in test_dict.items():
            if "Condition" in batch:
                counts = Counter(batch["Condition"])
                print(batch_key, counts)

        condition_counts = Counter()
        for _, batch in test_dict.items():
            if "Condition" in batch:
                condition_counts.update(batch["Condition"])

        print(condition_counts)

        return train_dict, test_dict


    def split_dict(self, input_dict, test_percentage):
        input_dict_copy = input_dict.copy()
        if not 0.0 <= test_percentage <= 1.0:
            raise ValueError("test_percentage must be a float between 0.0 and 1.0")

        num_test_items = int(len(input_dict_copy) * test_percentage)

        keys = [key for key in input_dict_copy.keys() if key != 0]
        test_keys = random.sample(keys, num_test_items)


        test_dict = {key: input_dict_copy.pop(key) for key in test_keys}
        train_dict = input_dict_copy

        return train_dict, test_dict

    def load_homo_batch_from_json_grakel(self, directory_path,
                                  batch_size,
                                  icd_codes,
                                  num_features,
                                  temp_file_path=None,
                                  refresh_graph=False,
                                  with_features=None,
                                  super_node=False,
                                  embedding_path='./embeddings/embeddings_dict.pkl',
                                  load_patient_labels=False):

        y_arg = "node_type"
        batches = self.load_batches(temp_file_path)
        if batches is not None and refresh_graph is False:
            return batches
        else:
            json_file_list = self.list_json_files(directory_path)
            group_size = batch_size/3
            json_file_list = self.reorder_and_balance_batches_grakel(json_file_list, int(group_size), batch_size)

            global_node_id = 0
            node_global_mapping = {}
            graph_id = 0
            icd_codes_mapping = {code: idx for idx, code in enumerate(icd_codes)}
            icd_codes_mapping['None'] = -1

            batches = {}
            for batch_idx in range(0, len(json_file_list), batch_size):
                print(f"start loading batch index {batch_idx}")
                batch_files = json_file_list[batch_idx:batch_idx + batch_size]

                adjacency_global_node_mapping = {}
                batch_node_mapping = {}
                adjacency_patient_mapping = {}
                node_patient_mapping = {}
                test_node_patient_mapping = {}
                patient_graph_id_mapping = {}
                patient_class_mapping = {}
                batch_node_id = 0
                node_batch_mapping = {}
                batch_node_mapping = {}
                node_embeddings_as_signals = torch.zeros(0)
                homo_data_list_batch = {}
                homo_data_list = []
                grakel_content = []
                homo_data_nodes_edges = []
                node_labels = torch.zeros(0)
                patient_node_labels = torch.zeros(0)
                graph_labels = torch.zeros(0)

                if super_node == True:
                    nodes["Patient"] = []

                grakel_y = []
                for adjacency_idx, file_path in enumerate(batch_files):

                    edges = []
                    nodes = {}
                    src_indices = []
                    dst_indices = []
                    edge_types = []
                    edge_type_mapping = {}
                    edge_type_counter = 0

                    local_node_id = 0
                    homo_data = Data()
                    homo_data.y = torch.zeros(0)

                    edges = []
                    nodes = {}

                    global_node_mapping = {}
                    with open(directory_path + "/" + file_path, 'r') as file:
                        data = json.load(file)

                    graph_label = data["attributes"]["class"]

                    graph_label_encoded = icd_codes_mapping[graph_label]
                    grakel_y.append(graph_label_encoded)
                    unique_patient_id = data["attributes"]["patient_reference"]
                    unique_patient_id = f"{graph_label}_" + unique_patient_id

                    if super_node == True:
                        if "Patient" not in nodes or unique_patient_id not in nodes["Patient"]:
                            patient_node = {"attributes": {"label": "Patient:" + unique_patient_id,
                                                           "patient_reference": unique_patient_id},
                                            "key": "Patient:" + unique_patient_id}
                            nodes["Patient"].append(patient_node)

                            if unique_patient_id not in global_node_mapping:
                                node_global_mapping[unique_patient_id] = global_node_id
                                global_node_mapping[global_node_id] = unique_patient_id
                                global_node_id += 1

                            node_patient_mapping[unique_patient_id] = unique_patient_id
                            node_batch_mapping[unique_patient_id] = batch_node_id
                            batch_node_mapping[batch_node_id] = unique_patient_id
                            batch_node_id += 1

                            node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                            node_type_label = "Patient"
                            node_type_index = node_types[node_type_label]
                            y = torch.tensor([node_type_index])
                            homo_data.y = torch.cat((homo_data.y, y))
                            node_labels = torch.cat((node_labels, y))

                    for node in data.get('nodes', []):
                        node_type, node_id = node['key'].split(":")
                        if node_type not in nodes:
                            nodes[node_type] = []
                        node["attributes"]["patient_reference"] = unique_patient_id
                        nodes[node_type].append(node)

                        if node_id not in node_global_mapping:
                            node_global_mapping[node_id] = global_node_id
                            global_node_mapping[global_node_id] = node_id
                            global_node_id += 1

                        node_patient_mapping[node_id] = unique_patient_id

                        node_batch_mapping[node_id] = local_node_id
                        batch_node_mapping[local_node_id] = node_id
                        local_node_id += 1

                        node_types = {node_type: idx for idx, (node_type, node_list) in enumerate(nodes.items())}
                        node_type_label = node["attributes"]["label"].split(":")[0]
                        node_type_index = node_types[node_type_label]
                        y = torch.tensor([node_type_index])
                        homo_data.y = torch.cat((homo_data.y, y))
                        node_labels = torch.cat((node_labels, y))

                        if 'attributes' in node and 'icd' in node['attributes']:
                            icd_label = node['attributes']['icd']
                            icd_label_mapped = torch.tensor([icd_codes_mapping[icd_label]])
                            patient_node_labels = torch.cat((patient_node_labels, icd_label_mapped))
                        else:
                            patient_node_labels = torch.cat((patient_node_labels, torch.tensor([-1])))

                        if super_node == True:
                            edge_label = "is-a"
                            src_idx = node_batch_mapping[unique_patient_id]
                            dst_idx = node_batch_mapping[node_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                            src_idx = node_batch_mapping[node_id]
                            dst_idx = node_batch_mapping[unique_patient_id]
                            src_indices.append(int(src_idx))
                            dst_indices.append(int(dst_idx))
                            if edge_label not in edge_type_mapping:
                                edge_type_mapping[edge_label] = edge_type_counter
                                edge_type_counter += 1
                            edge_types.append(edge_type_mapping[edge_label])

                    graph_labels = torch.cat((graph_labels, torch.tensor([graph_label_encoded])))
                    adjacency_global_node_mapping[adjacency_idx] = global_node_mapping
                    adjacency_patient_mapping[adjacency_idx] = unique_patient_id

                    patient_graph_id_mapping[unique_patient_id] = graph_id
                    patient_class_mapping[unique_patient_id] = graph_label
                    graph_id = graph_id + 1

                    for edge in data.get('edges', []):
                        source_type, source_id = edge['source'].split(":")
                        target_type, target_id = edge['target'].split(":")
                        edge_label = edge['attributes'].get('label', '')

                        src_idx = node_batch_mapping[source_id]
                        dst_idx = node_batch_mapping[target_id]

                        src_indices.append(int(src_idx))
                        dst_indices.append(int(dst_idx))

                        if edge_label not in edge_type_mapping:
                            edge_type_mapping[edge_label] = edge_type_counter
                            edge_type_counter += 1

                        edge_types.append(edge_type_mapping[edge_label])

                    if with_features:
                        embeddings = self.initialize_homo_node_embeddings_grakel(nodes, node_batch_mapping, num_features,
                                                                          embedding_path)
                        homo_data.x = embeddings
                        node_embeddings_as_signals = embeddings

                    edge_indices = torch.tensor([src_indices, dst_indices], dtype=torch.long)
                    edge_types_tensor = torch.tensor(edge_types, dtype=torch.long)

                    edge_index = torch.tensor(edge_indices, dtype=torch.long).contiguous()
                    edge_type = torch.tensor(edge_types_tensor, dtype=torch.long)

                    homo_data.edge_index = edge_index
                    homo_data.edge_type = edge_type

                    homo_data_list.append(homo_data)
                    grakel_content.append(data)

                grakel_obj = (homo_data_list, grakel_y)
                batches[batch_idx] = {"node_patient_mapping": node_patient_mapping,
                                      "adjacency_global_node_mapping": adjacency_global_node_mapping,
                                      "batch_node_mapping": batch_node_mapping,
                                      "node_batch_mapping": node_batch_mapping,
                                      "adjacency_patient_mapping": adjacency_patient_mapping,
                                      "patient_graph_id_mapping": patient_graph_id_mapping,
                                      "patient_class_mapping": patient_class_mapping,
                                      "data": homo_data,
                                      "node_labels": node_labels,
                                      "patient_node_labels": patient_node_labels,
                                      "graph_labels": graph_labels,
                                      "node_embeddings_as_signals": node_embeddings_as_signals,
                                      "raw": {"nodes": nodes, "edges": edges},
                                      "stats": {"num_nodes": len(node_global_mapping),
                                                "num_edge_types": len(edge_type_mapping),
                                                "batch_size": batch_size,
                                                "num_node_types": len(torch.unique(homo_data.y))
                                                },
                                      "graph_list": grakel_obj,
                                      "grakel_content": grakel_content
                                      }
            self.save_batches(batches, temp_file_path)
            return batches
