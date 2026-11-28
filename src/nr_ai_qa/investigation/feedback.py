"""Deterministic hypothesis updates and evidence-driven next actions."""
import copy


def evaluate(initial, results):
    hyps=copy.deepcopy(initial);updates=[]
    for h in hyps:
        hid=h['hypothesis_id'];support=[];contradict=[];observed=[];missing=[];reason='Required discriminating experiment not available.'
        status='INCONCLUSIVE'
        bg=results.get('BG-COMPONENT');numeric=results.get('NOISE-NUMERIC');decoder=results.get('BG-DECODER');stat=results.get('NOISE-STAT')
        if hid.startswith('H-BG-') and hid!='H-BG-DECODER-SLICE' and bg:
            rows=bg['records']; subset=[x for x in rows if x['A']==3824 and x['R'] in (.6699,.67)]
            valid=len(rows)==9 and all(r['native_bg_evidence']==r['expected_bg'] and
                r['parity_row_zero_weight']==0 and r['flipped_control_weight']==1 for r in rows)
            if hid=='H-BG-THRESHOLD':
                yes=valid and len(subset)==2 and all(x['native_bg_evidence']==2 and x['python_bg']==1 for x in subset)
                reason='Native and helper thresholds are distinct constants; binary32 conversion was recorded.'
            elif hid=='H-BG-CB-SIZE':
                yes=valid and any(x['native_K']!=x['python_crop_K'] for x in subset)
                reason='The helper crop K differs from native BG geometry for the observed boundary.'
            else:
                yes=valid and bg['mcs_count']>0 and not bg['mcs_in_mismatch_window']
                reason='No target rate in the enumerated SDK MCS tables falls in (2/3, 0.67].'
            if yes: status='SUPPORTED';support=['BG-COMPONENT']
            else: missing=['Expected valid discriminating observations'];reason='Sweep did not satisfy the declared criterion.'
        elif hid=='H-BG-DECODER-SLICE' and decoder:
            observed=['BG-DECODER'];status='INCONCLUSIVE'
            missing=['Discriminating evidence for downstream TB impact in an applicable supported domain']
            reason=('Direct component output and wrapper slicing were observed for one unscheduled configuration; '
                    'one case cannot prove general downstream impact or rule it out.')
        elif hid in ('H-NOISE-LLR-SCALING','H-NOISE-NUMERICAL-STABILITY') and numeric:
            rows=numeric['frames'];valid=len(rows)>=8 and all(x.get('same_iq') and x.get('numeric_detector') for x in rows)
            if valid:
                status='SUPPORTED' if hid=='H-NOISE-LLR-SCALING' else 'REFUTED'
                (support if status=='SUPPORTED' else contradict).append('NOISE-NUMERIC')
                reason='Controlled +36 dB change exceeds same-IQ clean-repeat LLR variation in every sample.'
            else: missing=['Eight valid paired observations satisfying the predeclared numerical detector']
        elif hid in ('H-NOISE-BLER-IMPACT','H-NOISE-NO-DETECTABLE-IMPACT') and stat:
            result=stat['paired_statistics'];significant=(result['discordant_clean_only']+result['discordant_biased_only']>0 and
                                                          result['mcnemar_exact_two_sided_p']<result['alpha_predeclared'])
            if hid=='H-NOISE-BLER-IMPACT':
                status='SUPPORTED' if significant else 'INCONCLUSIVE'
                reason='Exact paired McNemar result; no statistical equivalence conclusion is inferred.'
                if not significant:
                    observed.append('NOISE-STAT')
                    missing.append('Enough paired evidence to support a nonzero difference at the declared criterion')
            else:
                status='REFUTED' if significant else 'SUPPORTED'
                reason='Finite-sample non-detection only; this is not proof of no effect.'
            if status=='REFUTED': contradict.append('NOISE-STAT')
            elif status=='SUPPORTED': support.append('NOISE-STAT')
        elif hid=='H-HARNESS' and results.get('HARNESS-AUDIT'):
            status='NEEDS_HUMAN_REVIEW';support=['HARNESS-AUDIT']
            missing=['Original pre-fix host traceback as a persisted artifact']
            reason='Documentation and the later smoke are available; the original host traceback is not persisted.'
        else:
            missing=list(h['required_discriminating_tests'])
        h['status']=status;h['supporting_evidence_ids']=support;h['contradicting_evidence_ids']=contradict
        updates.append({'hypothesis_id':hid,'status':status,'supporting_checks':support,'contradicting_checks':contradict,
                        'missing_checks':missing,'evidence_ids':sorted(set(support+contradict+observed)),'status_reason':reason})
    return hyps,updates


def next_experiments(updates, already):
    status={x['hypothesis_id']:x['status'] for x in updates};out=[]
    if 'BG-COMPONENT' in already and 'BG-DECODER' not in already and status.get('H-BG-CB-SIZE')=='SUPPORTED':
        out.append('BG-DECODER')
    if 'NOISE-NUMERIC' in already and 'NOISE-STAT' not in already and status.get('H-NOISE-LLR-SCALING')=='SUPPORTED':
        out.append('NOISE-STAT')
    return out
