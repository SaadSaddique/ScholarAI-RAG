from unstructured.partition.pdf import partition_pdf


class UnstructuredParser:

    def parse(self, file_path):

        elements = partition_pdf(filename=file_path)

        text = ""

        for el in elements:
            text += str(el) + "\n"

        return text
