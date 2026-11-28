"""Host-only orchestration fixture; no fixture output is real GPU evidence."""
import hashlib,json
from pathlib import Path
from types import SimpleNamespace
import pytest
import numpy as np
from nr_ai_qa.regression_v2 import baseline


def test_complete_fixture_requalifies_and_detects_mount_tamper(tmp_path,monkeypatch):
    project=tmp_path/'project';project.mkdir()
    qa=project/'environment/stage1-python';qa.mkdir(parents=True);(qa/'dep.py').write_text('qa')
    venv=project/'sdk/aerial-cuda-accelerated-ran/pyaerial/.venv';site=venv/'lib/python3.12/site-packages';site.mkdir(parents=True);(site/'pkg.py').write_text('venv')
    (venv/'pyvenv.cfg').write_text('version=fixture');(project/'project.py').write_text('fixture')
    cfg=project/'configs/regression_v2';cfg.mkdir(parents=True);(cfg/'runtime_paths_v241.json').write_text(json.dumps({'paths':['/usr/a']}))
    model=project/'specs/coverage_models/pusch_v2_1.yaml';model.parent.mkdir(parents=True);model.write_text('model')
    monkeypatch.setattr(baseline,'ROOT',project)
    monkeypatch.setattr(baseline,'dependencies',lambda:{'project.py':'fixture'})
    monkeypatch.setattr(baseline.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout=baseline.PINNED_COMMIT+'\n'))
    class FakeCase:
        def __init__(self,x):self.x=x
        def model_dump(self,mode):return dict(self.x)
    monkeypatch.setattr(baseline,'validate_case',lambda x:FakeCase(x))
    class FakeRegistry:
        def __init__(self):
                self.profiles={'pusch':{cid:{'kind':'pusch','case_id':cid,'mcs':1,'num_prbs':1,'test_type':'golden','num_transport_blocks':1} for cid in baseline.PUSCH},
                               'ldpc':{'GOLD-QPSK':{'case_id':'GOLD-QPSK','test_type':'golden'}}}
    monkeypatch.setattr(baseline,'CoverageRegistry',FakeRegistry)
    monkeypatch.setattr(baseline,'evidence_is_gpu',lambda row:True)
    monkeypatch.setattr(baseline,'tbs_trace',lambda *a:{'expected_tbs':8,'Qm':2,'target_code_rate':.5})
    monkeypatch.setattr(baseline,'verify_probe',lambda folder,model,cases:{c['case_id']:{'sdk_tbs':8,'sdk_qm':2,'sdk_rate_numerator':512} for c in cases})
    def fake_probe(project_root,probe_root,*args):
        folder=probe_root/'rounds/round_01';folder.mkdir(parents=True);(folder/'sdk_probe_manifest.json').write_text('{}')
    monkeypatch.setattr(baseline,'run_probe',fake_probe)
    datahash=hashlib.sha256(b'image').hexdigest()
    entries=[{'path':'/usr/a','resolved_path':'/usr/a','sha256':datahash}]
    entries_sha=hashlib.sha256(json.dumps(entries,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    image={'status':'LOADED_FILES_HASHED','entries':entries,'entries_sha256':entries_sha,'unresolved':[],'devices':[]}
    def fake_preflight(project_root,runtime_root,stage,paths,deadline):
        runtime_root.mkdir(parents=True,exist_ok=True)
        (runtime_root/'image_paths.json').write_text(json.dumps({'paths':paths}))
        (runtime_root/f'image_{stage}.json').write_text(json.dumps(image))
        (runtime_root/f'image_{stage}.log').write_text('fixture')
        return image
    monkeypatch.setattr(baseline,'run_image_preflight',fake_preflight)
    class FakeExecutor:
        def __init__(self,registry):pass
        def _run(self,args,directory,ids,deadline,expected_cases,journal_context=None):
            directory.mkdir(parents=True);(directory/'evidence').mkdir()
            loaded=image|{'process_id':7,'native_trace_requested':True}
            (directory/'runtime_loaded.json').write_text(json.dumps(loaded))
            log='       7: calling init: /usr/a\n       7: transferring control: /usr/bin/python3\n'
            (directory/'container.log').write_text(log)
            from nr_ai_qa.regression_v2.runtime_inventory import parse_native_trace
            (directory/'runtime_trace.json').write_text(json.dumps(parse_native_trace(log,7)))
            env={'commit':baseline.PINNED_COMMIT,'image_digest':baseline.IMAGE_DIGEST,'GPU':'NVIDIA H20'}
            rows=[]
            for cid in ids:
                from nr_ai_qa.qa.runner import hash_array
                params=expected_cases[cid];payload=np.array([1],dtype=np.uint8);iq=np.array([1j],dtype=np.complex64)
                data=({'iq':iq,'tx_payload':payload,'rx_payload':payload,'crc':np.array([0],dtype=np.uint32)}
                      if params.get('kind')=='pusch' else {'payload_bytes':payload,'received_bytes':payload})
                np.savez_compressed(directory/'evidence'/f'{cid}.npz',**data)
                observation=({'frames':[{'valid_output':True,'bit_errors':0,'crc':[0],'data_re_count':132,'iq_sha256':hash_array(iq)}]}
                             if params.get('kind')=='pusch' else {'checks':{name:True for name in ('crc_and_segmentation','native_geometry','rate_matching_bits','decoded_shape','payload_recovered','tb_crc_pass')},'bit_errors':0,'tb_crc':0})
                if params.get('kind')=='pusch':(directory/'evidence'/f'{cid}.case.json').write_text(json.dumps(params))
                rows.append({'case_id':cid,'real_gpu':True,'status':'PASS','test_parameters':expected_cases[cid],
                             'actual_result':{'environment':env,'array_evidence':f'evidence/{cid}.npz',**observation},
                             'evidence_path':(directory/'evidence'/f'{cid}.json').relative_to(project).as_posix()})
            result={'status':'COMPLETED','records':rows,'commands':[{'log':(directory/'container.log').relative_to(project).as_posix(),'returncode':0}]}
            raw=[row | {'evidence_path':f"evidence/{row['case_id']}.json"} for row in rows]
            for row in raw:(directory/row['evidence_path']).write_text(json.dumps(row))
            (directory/'results.json').write_text(json.dumps(raw))
            from nr_ai_qa.regression_v2.exit_journal import write_exit_journal
            argv=['scripts/run_qa_container.sh','-m','nr_ai_qa.cli',*args,'--out',directory.relative_to(project).as_posix()]
            write_exit_journal(directory,journal_context,{'returncode':0,'argv':argv},expected_cases)
            return result
    monkeypatch.setattr(baseline,'GpuExecutor',FakeExecutor)
    q=baseline.create('unit-baseline',600)
    assert q['status']=='CURRENT_BASELINE_QUALIFIED'
    assert baseline._requalify(project/'reports/regression_v2/unit-baseline')[0]['qualified']
    from nr_ai_qa.regression_v2.baseline_recovery import recover_finalizing
    assert recover_finalizing('unit-baseline')['status']=='ALREADY_COUNTED_NO_REEXECUTION'
    # Simulate host failure after all subprocesses and runtime attestations completed,
    # but before the baseline checkpoint was recorded. This is an isolated fixture.
    baseline_root=project/'reports/regression_v2/unit-baseline'
    qfile=baseline_root/'baseline_qualification.json';qfile.rename(baseline_root/'fixture-preserved-qualification.json')
    recovered=recover_finalizing('unit-baseline')
    assert recovered['status']=='RECOVERED_VALIDATED'
    assert qfile.is_file() and baseline._requalify(baseline_root)[0]['qualified']
    assert recover_finalizing('unit-baseline')['status']=='ALREADY_COUNTED_NO_REEXECUTION'
    log=project/'reports/investigation/v241-runtime-unit-baseline/image_after.log'
    log.write_text('tampered')
    assert recover_finalizing('unit-baseline')['status']=='NEEDS_MANUAL_REVIEW'
    log.write_text('fixture')
    context_file=baseline_root/'exit_journal_context.json'
    original_context=context_file.read_text();altered=json.loads(original_context)
    altered['probe_sha256']='0'*64;context_file.write_text(json.dumps(altered))
    assert recover_finalizing('unit-baseline')['status']=='NEEDS_MANUAL_REVIEW'
    context_file.write_text(original_context)
    input_file=baseline_root/'baseline_inputs.json';original_input=input_file.read_text()
    altered_input=json.loads(original_input);altered_input['pusch'][0]['mcs']=9;input_file.write_text(json.dumps(altered_input))
    assert recover_finalizing('unit-baseline')['status']=='NEEDS_MANUAL_REVIEW'
    input_file.write_text(original_input)
    assert recover_finalizing('unit-baseline')['status']=='ALREADY_COUNTED_NO_REEXECUTION'
    # Wrong plan/policy/SDK and lost exit journal must not recover as a pass.
    checkpoint=qfile.read_text()
    for field in ('sdk_commit','plan_sha256','evidence_policy_sha256'):
        wrong=json.loads(checkpoint);wrong[field]='0'*64;qfile.write_text(json.dumps(wrong))
        assert recover_finalizing('unit-baseline')['status']=='NEEDS_MANUAL_REVIEW'
        qfile.write_text(checkpoint)
    planfile=baseline_root/'baseline_execution_plan.json';plantext=planfile.read_text()
    plan=json.loads(plantext);plan.append(plan[0]);planfile.write_text(json.dumps(plan))
    assert recover_finalizing('unit-baseline')['status']=='NEEDS_MANUAL_REVIEW'
    planfile.write_text(plantext)
    exitfile=project/'reports/ai/v241-unit-baseline/pusch/process_exit.json'
    exittext=exitfile.read_bytes();exitfile.unlink()
    assert recover_finalizing('unit-baseline')['status']=='NEEDS_MANUAL_REVIEW'
    exitfile.write_bytes(exittext)
    mount=project/'reports/regression_v2/unit-baseline/runtime/qa_after.json'
    mount.write_text('{}')
    with pytest.raises((ValueError,KeyError)):baseline._requalify(project/'reports/regression_v2/unit-baseline')
