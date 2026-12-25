# Elastic Motion Policy (EMP), IROS 2025: notebook example, adaptation tests and Table I, on the CPU.
#
#   docker build -t emp .
#   docker run --rm emp                                             # demo, a few minutes
#   docker run --rm emp python docker/adaptation.py                 # 50 new start and goal poses
#   docker run --rm emp python docker/lasa_table1.py                # Table I in full
#   docker run --rm -v <dir>:/out -e OUT_DIR=/out emp ...           # keep the results (dir writable for uid 1000)
#
# MOSEK needs a licence. Without one, docker/free_solver.py sends the problems to Clarabel.
# With one: -v <folder of mosek.lic>:/home/emp/mosek:ro
# LaTeX is there because the authors' plots use it (text.usetex).
FROM python:3.9-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgomp1 \
      texlive-latex-base texlive-latex-recommended texlive-latex-extra cm-super dvipng \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 emp

COPY docker/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir -r /opt/requirements.txt

# The repositories of dependency.yaml, which names no commits: the last ones before
# the code of this repository was published (20 December 2025).
COPY docker/fetch_deps.sh /opt/fetch_deps.sh
WORKDIR /home/emp/emp
RUN bash /opt/fetch_deps.sh /home/emp/emp

COPY . /home/emp/emp
RUN chown -R emp:emp /home/emp

USER emp
ENV MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
CMD ["bash", "docker/run_demo.sh"]
