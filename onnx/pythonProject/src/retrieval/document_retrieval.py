import requests
import os
from pdf2image import convert_from_path
import matplotlib.pyplot as plt
from byaldi import RAGMultiModalModel


docs_retrieval_model = RAGMultiModalModel.from_pretrained("vidore/colpali-v1.2")

def download_files():
    pdfs = {
        "MALM": "https://www.ikea.com/us/en/assembly_instructions/malm-4-drawer-chest-white__AA-2398381-2-100.pdf",
        "BILLY": "https://www.ikea.com/us/en/assembly_instructions/billy-bookcase-white__AA-1844854-6-2.pdf",
        "BOAXEL": "https://www.ikea.com/us/en/assembly_instructions/boaxel-wall-upright-white__AA-2341341-2-100.pdf",
        "ADILS": "https://www.ikea.com/us/en/assembly_instructions/adils-leg-white__AA-844478-6-2.pdf",
        "MICKE": "https://www.ikea.com/us/en/assembly_instructions/micke-desk-white__AA-476626-10-100.pdf",
    }

    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)

    for name, url in pdfs.items():
        response = requests.get(url)
        pdf_path = os.path.join(output_dir, f"{name}.pdf")

        with open(pdf_path, "wb") as f:
            f.write(response.content)

        print(f"Downloaded {name} to {pdf_path}")

    print("Downloaded files:", os.listdir(output_dir))


def convert_pdfs_to_images(pdf_folder):
    pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
    all_images = {}

    for doc_id, pdf_file in enumerate(pdf_files):
        pdf_path = os.path.join(pdf_folder, pdf_file)
        images = convert_from_path(pdf_path)
        all_images[doc_id] = images

    return all_images

def visualize_images(all_images):
    print(all_images)
    fig, axes = plt.subplots(1, len(all_images), figsize=(15, 10))

    for i, ax in enumerate(axes):
        img = all_images[i]
        ax.imshow(img)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def index_documents():
    docs_retrieval_model.index(
        input_path="data/", index_name="image_index", store_collection_with_index=False, overwrite=True,
        max_image_width = 10, max_image_height = 10
    )

def query(text_query: str):
    results = docs_retrieval_model.search(text_query, k=3)
    return results

def get_grouped_images(results, all_images):
    grouped_images = []

    for result in results:
        doc_id = result["doc_id"]
        page_num = result["page_num"]
        grouped_images.append(
            all_images[doc_id][page_num - 1]
        )  # page_num are 1-indexed, while doc_ids are 0-indexed. Source https://github.com/AnswerDotAI/byaldi?tab=readme-ov-file#searching

    return grouped_images


import matplotlib.pyplot as plt
import math


def plot_original(or_images):
    print("plot_original")

    # Calculate the number of images in or_images[0]
    num_images = len(or_images[0])

    # Calculate the number of columns (you can set a maximum number of columns, e.g., 8)
    max_columns = 8
    num_columns = min(num_images, max_columns)

    # Calculate the number of rows based on the number of columns
    num_rows = math.ceil(num_images / num_columns)

    # Create subplots with dynamic rows and columns
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(15, 2 * num_rows))

    # Flatten the axes array for easier iteration (it will work even if there are extra rows or columns)
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i < num_images:
            img = or_images[0][i]
            ax.imshow(img)
            ax.axis("off")
        else:
            ax.axis("off")  # Hide any extra subplots if we have fewer images than subplots

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("download_files")
    # download_files()
    print("convert_pdfs_to_images")
    al_images = convert_pdfs_to_images("data/")
    # plot_original(al_images)
    print("index_documents")
    index_documents()
    print("query")
    queries = ["how can i see detailed invoice", "what is my bill", "last date to pay", "split of the bill", "bill history", "payment history", "my address"]
    for q in queries:
        print("Query is:" + q)
        matched_images = query(q)
        print("get_grouped_images")
        groupe_images = get_grouped_images(matched_images, al_images)
        print("visualize_images")
        visualize_images(groupe_images)