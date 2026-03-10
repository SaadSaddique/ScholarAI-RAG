import os

class DocumentLoader:
    def __init__(self, folder_path):
        self.folder_path = folder_path

    def load_pdfs(self):
        pdfs = [os.path.join(self.folder_path, f)
                for f in os.listdir(self.folder_path)
                if f.endswith(".pdf")]
        return pdfs
