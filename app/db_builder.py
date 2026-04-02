"""""
RLS Production Dataset Loader
Loads GSM8K, MATH, NarrativeQA, VQAv2, ScienceQA-IMG,
Needle-in-a-Haystack synthetic data.

Writes to:
  - Neo4j (graph structure)
  - ChromaDB (vector search)
"""

from __future__ import annotations
import os
import json
from glob import glob
from typing import List, Dict, Any

from neo4j import GraphDatabase, basic_auth
import chromadb
from sentence_transformers import SentenceTransformer

from ..common.config import settings



class DatasetDBBuilder:
    """
    A full production dataset ingester for RLS.
    Loads all public benchmarks used in the Titans++ paper.
    """

    def __init__(self):
        # --- Neo4j connection ---
        self.driver = GraphDatabase.driver(
            Config.NEO4J_URI,
            auth=basic_auth(Config.NEO4J_USER, Config.NEO4J_PASSWORD)
        )
        self.driver.verify_connectivity()

        # --- ChromaDB connection ---
        self.chroma = chromadb.HttpClient(
            host=Config.CHROMA_HOST,
            port=Config.CHROMA_PORT
        )
        self.collection = self.chroma.get_or_create_collection("rls_corpus")

        # --- Embedding Model ---
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # -------------------------------------------------------------------------
    # 1) Neo4j Helpers
    # -------------------------------------------------------------------------
    def _neo4j_write(self, cypher: str, params: Dict[str, Any]):
        with self.driver.session() as session:
            session.run(cypher, **params)

    def write_document_node(self, dataset: str, doc_id: str, text: str):
        cypher = """
        MERGE (d:Document {id: $doc_id})
        SET d.dataset = $dataset, d.text = $text
        """
        self._neo4j_write(cypher, {
            "dataset": dataset,
            "doc_id": doc_id,
            "text": text
        })

    def write_qa_pair(self, dataset: str, qid: str, question: str, answer: str):
        cypher = """
        MERGE (q:QA {id: $id})
        SET q.dataset=$dataset, q.question=$question, q.answer=$answer
        """
        self._neo4j_write(cypher, {
            "dataset": dataset,
            "id": qid,
            "question": question,
            "answer": answer
        })

    def link_doc_to_qa(self, doc_id: str, qid: str):
        cypher = """
        MATCH (d:Document {id: $doc_id})
        MATCH (q:QA {id: $qid})
        MERGE (d)-[:HAS_QUESTION]->(q)
        """
        self._neo4j_write(cypher, {"doc_id": doc_id, "qid": qid})

    def write_image_node(self, image_id: str, path: str, question: str):
        cypher = """
        MERGE (i:Image {id: $id})
        SET i.path=$path, i.question=$question
        """
        self._neo4j_write(cypher, {
            "id": image_id,
            "path": path,
            "question": question
        })

    # -------------------------------------------------------------------------
    # 2) Chroma DB Ingest
    # -------------------------------------------------------------------------
    def index_chunks(self, docs: List[str], ids: List[str]):
        embeds = self.embedder.encode(docs).tolist()
        self.collection.add(
            documents=docs,
            ids=ids,
            embeddings=embeds
        )

    # -------------------------------------------------------------------------
    # 3) Load Public Datasets
    # -------------------------------------------------------------------------

    # --- GSM8K ---------------------------------------------------------------
    def ingest_gsm8k(self, path: str):
        gsm_path = os.path.join(path, "*.jsonl")
        all_docs = []
        all_ids = []

        for file in glob(gsm_path):
            for line in open(file, "r"):
                item = json.loads(line)
                qid = "gsm8k_" + item["question"][:40].replace(" ", "_")
                
                self.write_qa_pair("GSM8K", qid, item["question"], item["answer"])

                all_docs.append(item["question"] + "\n" + item["answer"])
                all_ids.append(qid)

        self.index_chunks(all_docs, all_ids)
        print("✔ GSM8K ingested")

    # --- MATH ----------------------------------------------------------------
    def ingest_math(self, path: str):
        math_path = os.path.join(path, "*.json")
        all_docs = []
        all_ids = []

        for file in glob(math_path):
            item = json.load(open(file))
            qid = "math_" + item["problem"][:40].replace(" ", "_")

            self.write_qa_pair("MATH", qid, item["problem"], item["solution"])

            all_docs.append(item["problem"] + "\n" + item["solution"])
            all_ids.append(qid)

        self.index_chunks(all_docs, all_ids)
        print("✔ MATH ingested")

    # --- NarrativeQA ---------------------------------------------------------
    def ingest_narrativeqa(self, summaries_path: str, qa_path: str):
        summaries = json.load(open(summaries_path))
        qas = json.load(open(qa_path))

        # Write documents
        for story in summaries:
            doc_id = "nqa_story_" + story["id"]
            self.write_document_node("NarrativeQA", doc_id, story["summary"])

        # Write QA
        for qa in qas:
            qid = "nqa_q_" + qa["question_id"]
            self.write_qa_pair("NarrativeQA", qid, qa["question"], qa["answers"][0])

            # Link QA to story
            story_id = "nqa_story_" + qa["document_id"]
            self.link_doc_to_qa(story_id, qid)

        print("✔ NarrativeQA ingested")

    # --- Needle-in-a-Haystack ------------------------------------------------
    def ingest_needle(self, text: str, needle: str):
        """
        Creates a synthetic 1M-token 'Needle' document.
        """

        doc_id = "needle_longdoc"
        longdoc = (text * 20000).replace("\n", " ") + " " + needle

        self.write_document_node("Needle", doc_id, longdoc)

        self.index_chunks([longdoc], [doc_id])

        print("✔ Needle-in-a-Haystack ingested")

    # --- VQAv2 ---------------------------------------------------------------
    def ingest_vqav2(self, questions_json: str, annotations_json: str):
        qlist = json.load(open(questions_json))
        alist = json.load(open(annotations_json))

        img_docs = []
        img_ids = []

        for q, a in zip(qlist["questions"], alist["annotations"]):
            img_id = f"vqav2_{q['image_id']}"
            question = q["question"]
            ans = a["multiple_choice_answer"]

            self.write_image_node(img_id, f"images/{q['image_id']}.jpg", question)

            img_docs.append(question + " " + ans)
            img_ids.append(img_id)

        self.index_chunks(img_docs, img_ids)
        print("✔ VQAv2 ingested")

    # --- ScienceQA-IMG -------------------------------------------------------
    def ingest_scienceqa(self, json_dataset: str):
        data = json.load(open(json_dataset))

        img_docs, img_ids = [], []

        for qid, q in data.items():
            qtext = q["question"]
            ans = q["answer"]
            img_path = q.get("image_path")

            node_id = f"scienceqa_{qid}"
            self.write_image_node(node_id, img_path, qtext)

            img_docs.append(qtext + " " + ans)
            img_ids.append(node_id)

        self.index_chunks(img_docs, img_ids)
        print("✔ ScienceQA ingested")