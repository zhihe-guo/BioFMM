"""Scalar/source audit only: no Torch, NumPy or raw-array loading on the client."""
from pathlib import Path
import ast
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from biofmm.complexity import residual_near_reach


def main():
    out=ROOT/'results/stage8_complexity';out.mkdir(parents=True,exist_ok=True)
    files=['biofmm/soft_hierarchy.py','biofmm/fmm.py','biofmm/near_field.py',
           'biofmm/complexity.py','tests/test_sparse_leaf_near.py','tests/test_sparse_leaf_mace.py']
    parsed={}
    for name in files:
        raw=(ROOT/name).read_bytes();ast.parse(raw,filename=name)
        parsed[name]=hashlib.sha256(raw).hexdigest()
    selected=json.loads((ROOT/'STAGE6_SELECTED.json').read_text(encoding='utf-8-sig'))
    frozen=ROOT/'artifacts/stage6_server/20261114/v21_1_source'
    baseline={name:hashlib.sha256((frozen/name).read_bytes()).hexdigest()
              for name in ('biofmm/soft_hierarchy.py','biofmm/fmm.py','biofmm/near_field.py')}
    test_counts={}
    for name in ('tests/test_sparse_leaf_near.py','tests/test_sparse_leaf_mace.py',
                 'tests/test_soft_hierarchy.py','tests/test_soft_topology_execution.py',
                 'tests/test_near_field_streaming.py'):
        count=0
        for node in ast.parse((ROOT/name).read_bytes()).body:
            if not isinstance(node,ast.FunctionDef) or not node.name.startswith('test_'):continue
            cases=1
            for deco in node.decorator_list:
                if isinstance(deco,ast.Call) and ast.unparse(deco.func)=='pytest.mark.parametrize':
                    cases*=len(ast.literal_eval(deco.args[1]))
            count+=cases
        test_counts[name]=count
    cases=[]
    for name in ('atom_singleton_exact','atom_legacy_radius_control','residue_legacy'):
        path=ROOT/'results/stage7_local'/f'{name}.json'
        d=json.loads(path.read_text(encoding='utf-8-sig'))
        radius=max(d['leaf_radius_range_A'])
        cases.append({'case':name,'N':d['atoms'],'chemical_units':d['chemical_units'],
             'leaves':d['leaves'],'near_leaf_blocks':d['near_blocks'],
             'possible_unordered_leaf_blocks_including_diagonal':d['leaves']*(d['leaves']+1)//2,
             'weighted_near_fraction':d['weighted_near_fraction'],
             'radius_certificate':residual_near_reach(radius),
             'old_group_scan_membership_tests':d['atoms']*d['chemical_units'],
             'new_group_assignments':d['atoms'],
             'source':str(path.relative_to(ROOT)),
             'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'scope':'Existing scalar descriptors; weight mass is not the count of nonzero physical pairs'})
    radius_examples=[]
    for n in (512,2048,8192,32768):
        inflation=1e-9+math.log(n)/8
        radius_examples.append({'N':n,'legacy_singleton_global_inflation_A':inflation,
                               'certificate':residual_near_reach(math.sqrt(3)*1.5+inflation)})
    src=(ROOT/'biofmm/soft_hierarchy.py').read_text(encoding='utf-8-sig')
    near=(ROOT/'biofmm/near_field.py').read_text(encoding='utf-8-sig')
    sparse=ast.parse(near)
    func=next(n for n in sparse.body if isinstance(n,ast.FunctionDef) and n.name=='sparse_leaf_energy')
    called={ast.unparse(n.func) for n in ast.walk(func) if isinstance(n,ast.Call)}
    checks={'six_changed_files_parse':len(parsed)==6,
            'group_rescan_removed':'for i,rid in enumerate(atom_res_cpu) if rid==r' not in src,
            'sparse_calls_reference_leaf_coalescer':'op._near_pairs' in called,
            'sparse_no_direct_dense_or_global_triangle_call':not({'prepare_geometry','support_matrix','torch.triu_indices'}&called),
            'singleton_certificate_above_20_A':residual_near_reach(math.sqrt(3)*1.5)['sufficient_zero_near_atom_distance']>20.,
            'residue_certificate_above_57_A':cases[2]['radius_certificate']['sufficient_zero_near_atom_distance']>57.,
            'residue_near_count_equals_all_leaf_pair_count':cases[2]['near_leaf_blocks']==cases[2]['possible_unordered_leaf_blocks_including_diagonal'],
            'frozen_reference_files_unchanged':all(digest==selected['source_manifest']['files'][name] for name,digest in baseline.items()),
            'prepared_test_case_count32':sum(test_counts.values())==32}
    cloud=ROOT/'results/stage8_complexity/cloud597_verification.json'
    cloud_pass=cloud.exists() and json.loads(cloud.read_text(encoding='utf-8-sig')).get('completed') is True
    report={'completed':all(checks.values()),'scope':'Static and scalar audit; cloud numerical validation is separately linked',
            'source_sha256':parsed,'checks':checks,'cases':cases,'legacy_radius_examples':radius_examples,
            'frozen_source_sha256':baseline,'prepared_pytest_case_counts':test_counts,
            'raw_arrays_loaded_locally':False,'torch_imported_locally':'torch' in sys.modules,
            'numerical_experiments_executed_by_this_local_script':0,
            'numerical_tests_status':'32 cloud tests passed; see cloud597_verification.json' if cloud_pass else 'prepared; pending cloud verification',
            'numerical_validation_completed':cloud_pass,'benchmark_completed':False,
            'full_linear_complexity_proved':False,'faster_than_Direct_measured':False}
    assert not report['torch_imported_locally']
    (out/'static_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'completed':report['completed'],'checks':checks,
        'certified_zero_near_distances_A':{c['case']:c['radius_certificate']['sufficient_zero_near_atom_distance'] for c in cases},
        'numerical_tests_status':report['numerical_tests_status'],'torch_imported_locally':False}))


if __name__=='__main__':main()
