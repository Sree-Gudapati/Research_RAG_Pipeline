import os
import tarfile
import urllib.request
import subprocess
import shutil
import glob
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ArxivIngestor:
    def __init__(self, output_dir: str = "arxiv_data"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def download_source(self, arxiv_id: str) -> str:
        """
        Downloads the LaTeX source tarball for a given arXiv ID.
        Returns the path to the directory containing it.
        """
        # define url to get data from
        url = f"https://arxiv.org/e-print/{arxiv_id}"

        #directories to save the retrieved data. 
        tarball_path = os.path.join(self.output_dir, f"{arxiv_id}.tar.gz")
        extract_dir = os.path.join(self.output_dir, arxiv_id)

        # skip redownloading if already extracted before
        if not os.path.exists(extract_dir):

            # build the request
            logger.info(f"Downloading source for {arxiv_id}...")
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})

            #try download by sending req
            try:
                with urllib.request.urlopen(req) as response, open(tarball_path, 'wb') as out_file:
                    shutil.copyfileobj(response, out_file)
            except Exception as e:
                logger.error(f"Failed to download: {e}")
                raise

            # extract the tar file        
            logger.info(f"Extracting {tarball_path} to {extract_dir}...")
            os.makedirs(extract_dir, exist_ok=True)
            try:
                with tarfile.open(tarball_path, "r:gz") as tar:
                    tar.extractall(path=extract_dir)
            except Exception as e:
                logger.error(f"Extraction failed: {e}")
                raise
        else:
            logger.info(f"Source for {arxiv_id} already exists.")

        return extract_dir



    def _find_main_tex(self, extract_dir: str) -> str:
        """
        Attempts to find the main .tex file in the extracted directory.
        arXiv usually requires the main file to be easily identifiable or there is only one.
        The reason we want to do this is because the tool LateXML takes only one parent files and
        will splice in all children tex files in their respective locations
        """
        # find all tex files
        tex_files = glob.glob(os.path.join(extract_dir, "*.tex"))
        if not tex_files:
            raise FileNotFoundError("No .tex files found in the extracted archive.")
        
        # try to find main.tex first if not find all tex files and look for //docuemnts class
        #
        for f in tex_files:
            if os.path.basename(f) == "main.tex":
                return f
        
        for f in tex_files:
            with open(f, 'r', errors='ignore') as file:
                if "\\documentclass" in file.read():
                    return f

        # Fallback to the first one
        return tex_files[0]

    def run_latexml(self, extract_dir: str) -> str:
        """
        Runs LaTeXML on the main .tex file to generate semantic HTML.
        Requires 'latexml' and 'latexmlpost' installed on the system.
        Returns the path to the generated HTML file.
        """
        try:
            main_tex = self._find_main_tex(extract_dir)
        except FileNotFoundError as e:
            logger.error(e)
            raise

        base_name = os.path.splitext(os.path.basename(main_tex))[0]
        xml_path = os.path.join(extract_dir, f"{base_name}.xml")
        html_path = os.path.join(extract_dir, f"{base_name}.html")

        # Skip if already compiled
        if os.path.exists(html_path):
            logger.info(f"HTML already exists at {html_path}")
            return html_path

        logger.info(f"Running latexml on {main_tex}...")
        # Compile to XML first
        try:
            subprocess.run([
                "latexml", 
                f"--dest={os.path.basename(xml_path)}", 
                os.path.basename(main_tex)
            ], cwd=extract_dir, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"LaTeXML failed: {e.stderr.decode()}")
            raise

        logger.info(f"Running latexmlpost to generate HTML...")
        # Post-process XML to HTML5
        try:
            subprocess.run([
                "latexmlpost", 
                "--format=html5", 
                f"--dest={os.path.basename(html_path)}", 
                os.path.basename(xml_path)
            ], cwd=extract_dir, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"LaTeXMLpost failed: {e.stderr.decode()}")
            raise

        logger.info(f"Successfully generated {html_path}")
        return html_path

    def process_pipeline(self, arxiv_id: str) -> str:
        """
        Chains downloading and LaTeXML conversion.
        """
        extract_dir = self.download_source(arxiv_id)
        html_path = self.run_latexml(extract_dir)
        return html_path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest arXiv paper to Semantic HTML.")
    parser.add_argument("arxiv_id", help="The arXiv ID (e.g. 1706.03762 for Attention is All You Need)")
    args = parser.parse_args()
    
    ingestor = ArxivIngestor()
    result = ingestor.process_pipeline(args.arxiv_id)
    print(f"Pipeline complete. Output HTML: {result}")
