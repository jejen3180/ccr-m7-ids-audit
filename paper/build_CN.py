"""Build the Computer Networks (Elsevier CAS-DC) manuscript PDF."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def run(cmd):
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        print('COMMAND FAILED:', ' '.join(cmd))
        print(r.stdout[-2000:])
        print(r.stderr[-1000:])
        sys.exit(1)
    return r.stdout
def build(base):
    for _ in range(2):
        run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', base + '.tex'])
    run(['bibtex', base])
    for _ in range(2):
        run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', base + '.tex'])
    log = open(os.path.join(HERE, base + '.log'), encoding='utf-8', errors='ignore').read()
    bad = [l for l in log.splitlines() if 'undefined' in l.lower() or l.startswith('! LaTeX Error') or 'Fatal error' in l]
    out = [l for l in log.splitlines() if l.startswith('Output written on')]
    print(base, out[-1] if out else 'NO OUTPUT', 'problems:', len(bad))
    for l in bad[:10]: print(' ',l)
if __name__ == '__main__':
    build('main_CN')
