"""Host-only provenance and schema checks for the BG boundary."""
import argparse
import hashlib
import json
from pathlib import Path

from nr_ai_qa.investigation.cli import load_run
from nr_ai_qa.qa.oracle import mcs_parameters
from nr_ai_qa.schemas.ldpc_case import LdpcCase


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    root,identity=load_run(args.run_id)
    sdk=Path('/root/NR-AI-QA/sdk/aerial-cuda-accelerated-ran/pyaerial/src/aerial/phy5g/ldpc')
    files=[]
    for name in ('util.py','decoder.py','encoder.py'):
        path=sdk/name;lines=path.read_text().splitlines()
        needles=('get_base_graph','get_code_block_size','bits[:cb_size','np.float32(code_rate)','2 / 3')
        files.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                      'line_numbers':{n:[i+1 for i,line in enumerate(lines) if n in line] for n in needles}})
    probes=[]
    for a in (3823,3824,3825):
        for rate in (.6699,.67,.6701):
            raw={'case_id':'V23-SCHEMA-PROBE','requirement_ids':['R-BG'],'test_type':'golden',
                 'tb_size':a,'mcs':9,'code_rate':rate,'rv':0,'num_prbs':32,'data_re_per_prb':132,
                 'channel_type':'noiseless','esno_db':None,'seed':1,'samples':1,
                 'expected_behavior':'round_trip','risk_tags':[],'fault':None}
            try: LdpcCase.model_validate(raw);status='ACCEPTED';reason=None
            except ValueError as exc:
                status='BLOCKED';reason='; '.join(x['msg'] for x in exc.errors(include_input=False)) if hasattr(exc,'errors') else str(exc)
            probes.append({'A':a,'R':rate,'status':status,'reason':reason,
                           'mcs9_rate':mcs_parameters(9)[1]})
    result={'run_id':args.run_id,'sdk_commit':identity['sdk_commit'],'model_sha256':identity['model_sha256'],
            'scope':'static host source and existing LdpcCase scheduled-profile validator; no GPU operation',
            'source_files':files,'scheduled_schema_probes':probes,
            'note':'Blocked scheduled-profile probes are not evidence that lower-level component APIs cannot run.'}
    (root/'host_bg_path_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'scheduled_schema_blocked':sum(x['status']=='BLOCKED' for x in probes),'total':len(probes)}))


if __name__=='__main__':main()
