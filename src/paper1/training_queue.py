"""Single-GPU background supervisor for TrainDev pilot verification and full bank training."""
from pathlib import Path
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from .io import ROOT,read,write_json,write_csv,identity,sha,versions
from .training import implementation,verify_execution,evaluate_torchvision_traindev_map,evaluate_ultralytics_traindev_map
from .bank_rebuild import construct_untrained_model,ULTRALYTICS_ARCH_YAML,settings
from .contracts import assert_new_execution
from .training_safety import quality_check,job_runtime


def available_memory_GB():
    if os.name!='nt':return 8.
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['totalPhysical','availablePhysical','totalPageFile','availablePageFile','totalVirtual','availableVirtual','availableExtendedVirtual']]
    status=Memory();status.length=ctypes.sizeof(status);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.availablePhysical/2**30


def gpu_status():
    try:
        out=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,timeout=8).strip().split(',')
        return dict(zip(['GPU_utilization_percent','GPU_memory_used_MiB','GPU_memory_total_MiB','GPU_temperature_C','GPU_power_W'],[x.strip() for x in out]))
    except Exception as exc:return {'GPU_monitor_error':str(exc)}


def _pid_alive(pid):
    if os.name=='nt':
        kernel=ctypes.windll.kernel32;kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x1000,False,int(pid))
        if not handle:return False
        code=ctypes.c_ulong();kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code));kernel.CloseHandle(ctypes.c_void_p(handle))
        return code.value==259
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def prepare_execution(config=None,*,pilot=False):
    runtime=read(config or ROOT/'configs/train_bank.json')
    bank_root=ROOT/settings()['output']
    if not runtime.get('training_authorized'):raise ValueError('Training execution is not authorized')
    run_name=runtime['pilot_run_id'] if pilot else runtime['run_id']
    run=ROOT/'training_runs'/run_name
    if (run/'EXECUTION.json').exists():verify_execution(run);return run
    planned=read(bank_root/'PLANNED_MODELS.json')
    if not pilot and any(m.get('status')!='pending_training' for ms in planned.values() for m in ms):
        raise RuntimeError('Refusing to replace a registered bank')
    run.mkdir(parents=True,exist_ok=True);write_json(run/'CONTROL.json',{'action':'run'})
    runtime['max_data_workers']=max(1,min(int(runtime['max_data_workers']),int(max(2.,available_memory_GB()-2.))))
    jobs={};order=[];seen_jids=set()
    banks=[runtime.get('pilot_bank','aerial')] if pilot else ['aerial','aitod','coco']
    for bank in banks:
        for spec in planned[bank]:
            jid=spec['training_run_id']
            if jid in seen_jids:continue
            base=read(bank_root/'jobs'/(jid+'.json'))
            if pilot and int(base['seed'])!=int(runtime.get('pilot_seed',17)):continue
            if pilot and runtime.get('pilot_architectures') and base['architecture'] not in set(runtime['pilot_architectures']):continue
            seen_jids.add(jid)
            if not base.get('training_data_sha256') or not base.get('development_data_sha256'):
                raise RuntimeError('Raw data were not bound before training')
            base_sha=base.pop('recipe_sha256')
            effective_runtime=job_runtime(runtime,base)
            effective={**base,'base_recipe_sha256':base_sha,'execution_version':runtime['version'],
                'is_traindev_pilot':bool(pilot),
                'recipe':{**base['recipe'],'automatic_mixed_precision':effective_runtime['precision']=='bfloat16',
                    'autocast_dtype':effective_runtime['precision'],'allow_tf32':runtime['allow_tf32'],
                    'epochs':int(runtime.get('pilot_epochs',20)) if pilot else int(base['recipe']['epochs']),
                    'val_interval_epochs':int(runtime.get('pilot_val_interval',5)) if pilot else int(base['recipe'].get('val_interval_epochs',5)),
                    'design_status':'traindev_convergence_pilot' if pilot else 'locked_for_user_authorized_bank_training'}}
            effective['recipe_sha256']=identity(effective)
            path=run/'jobs'/(jid+'.json');write_json(path,effective);jobs[jid]=sha(path)
            if not pilot:
                for s in planned[bank]:
                    if s['training_run_id']==jid:
                        s.update(recipe_sha256=effective['recipe_sha256'],training_job_manifest=str(path.resolve()))
                        s['provenance'].update(training_recipe=effective['recipe_sha256'],execution_version=runtime['version'],
                            training_job_manifest=str(path.resolve()),precision=effective_runtime['precision'])
            order.append(jid)
    # Run faster Ultralytics architectures first in pilot/queue, then Torchvision-GN
    bank_order={'aerial':0,'aitod':1,'coco':2}
    arch_order={'YOLO11s':0,'YOLOv10s':1,'RTDETR_L':2,'FCOS':3,'RetinaNet':4,'FasterRCNN':5}
    details={jid:read(run/'jobs'/(jid+'.json')) for jid in order}
    seeds=sorted({int(details[j]['seed']) for j in order})
    order.sort(key=lambda jid:(seeds.index(int(details[jid]['seed'])),bank_order[details[jid]['bank']],arch_order.get(details[jid]['architecture'],99)))
    record={'runtime':runtime,'is_traindev_pilot':bool(pilot),'job_order':order,'job_sha256':jobs,
        'implementation':implementation(),'dependencies':versions(),
        'raw_data_manifest_sha256':sha(bank_root/'COMPLETE.json'),
        'initialization':'random_from_scratch','TargetEval_access_authorized':False}
    record['execution_sha256']=identity(record);write_json(run/'EXECUTION.json',record)
    if not pilot:
        write_json(bank_root/'PLANNED_MODELS.json',planned)
        write_json(ROOT/'configs/models.json',planned)
        write_json(bank_root/'TRAINING_EXECUTION.json',{'run':str(run),'execution_sha256':record['execution_sha256']})
    write_json(run/'QUEUE_STATUS.json',{'status':'prepared','pilot':bool(pilot),'jobs':len(order),'job_order':order,'training_started':False})
    return run


def _evaluate_pilot_multiresolution(run,execution):
    """Evaluate all completed pilot checkpoints on TrainDev across 480/640/800/1280."""
    import torch
    runtime=execution['runtime']
    resolutions=[int(r) for r in runtime.get('pilot_eval_resolutions',[480,640,800,1280])]
    rows=[]
    for jid in execution['job_order']:
        receipt_path=run/'receipts'/(jid+'.json')
        if not receipt_path.exists():continue
        receipt=read(receipt_path);job=read(run/'jobs'/(jid+'.json'));arch=job['architecture']
        ckpt=Path(receipt['checkpoint'])
        if arch in ULTRALYTICS_ARCH_YAML:
            for res in resolutions:
                ev=evaluate_ultralytics_traindev_map(ckpt,job['development_data'],job['category_ids'],runtime,input_size=res,architecture=arch,batch=4 if res>=1280 else 16)
                rows.append({'job':jid,'architecture':arch,'family':job['detector_family'],'input_size':res,
                    'selected_epoch':receipt['selected_epoch'],'completed_epochs':receipt['completed_epochs'],
                    'TrainDev_mAP50_95':ev['mAP50_95'],'TrainDev_mAP50':ev['mAP50'],
                    'AP_small':ev['AP_small'],'AP_medium':ev['AP_medium'],'AP_large':ev['AP_large'],
                    'predictions':ev['predictions'],'elapsed_seconds':receipt.get('worker_elapsed_seconds'),
                    'scope':'TrainDev_only_no_Source_Cal_Eval_access'})
        else:
            model=construct_untrained_model(job,for_training=False).to(runtime['device']).eval()
            state=torch.load(ckpt,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model_state_dict'] if 'model_state_dict' in state else state,strict=True)
            for res in resolutions:
                ev=evaluate_torchvision_traindev_map(model,job['development_data'],job['category_ids'],runtime,input_size=res,architecture=arch,batch=2 if res>=1280 else 8)
                rows.append({'job':jid,'architecture':arch,'family':job['detector_family'],'input_size':res,
                    'selected_epoch':receipt['selected_epoch'],'completed_epochs':receipt['completed_epochs'],
                    'TrainDev_mAP50_95':ev['mAP50_95'],'TrainDev_mAP50':ev['mAP50'],
                    'AP_small':ev['AP_small'],'AP_medium':ev['AP_medium'],'AP_large':ev['AP_large'],
                    'predictions':ev['predictions'],'elapsed_seconds':receipt.get('worker_elapsed_seconds'),
                    'scope':'TrainDev_only_no_Source_Cal_Eval_access'})
            del model;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    write_csv(run/'PILOT_TRAINDEV_COMPETITIVENESS.csv',rows)
    return rows


def run_queue(run):
    run=assert_new_execution(run,ROOT);execution=verify_execution(run);runtime=execution['runtime'];pilot=bool(execution.get('is_traindev_pilot',False))
    lock=run/'SUPERVISOR.lock'
    if lock.exists():
        prior=read(lock)
        if _pid_alive(prior['pid']):raise RuntimeError('Training supervisor is already running')
        lock.unlink()
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,json.dumps({'pid':os.getpid()}).encode());os.close(fd)
    completed=[];failed={}
    def status(**extra):
        write_json(run/'QUEUE_STATUS.json',{'supervisor_pid':os.getpid(),'updated_unix':time.time(),'pilot':pilot,
            'jobs_total':len(execution['job_order']),'jobs_completed':len(completed),'completed':completed,
            'failed':failed,'available_RAM_GB':round(available_memory_GB(),2),**gpu_status(),**extra})
    def worker(jid,batch_limit=None):
        log=run/'logs'/(jid+'.log');log.parent.mkdir(exist_ok=True)
        args=[sys.executable,'-u','-B',str(ROOT/'tools/train_bank.py'),'worker','--run',str(run),'--job',jid]
        if batch_limit:args+=['--batch-limit',str(batch_limit)]
        env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS=str(runtime['cpu_threads']),MKL_NUM_THREADS=str(runtime['cpu_threads']),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
        with log.open('a',encoding='utf-8') as stream:
            p=subprocess.Popen(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            while p.poll() is None:
                progress=run/'models'/jid/'progress.json'
                status(status='pilot_training' if pilot else 'training',current_job=jid,worker_pid=p.pid,
                    progress=read(progress) if progress.exists() else {},log=str(log))
                time.sleep(10)
            return p.returncode
    try:
        for jid in execution['job_order']:
            if read(run/'CONTROL.json')['action']!='run':status(status='paused');return 0
            if shutil.disk_usage(run).free<runtime['minimum_free_disk_GB']*2**30:status(status='disk_space_guard');return 1
            receipt=run/'receipts'/(jid+'.json')
            if receipt.exists():
                r=read(receipt)
                if r.get('training_completed') and r.get('quality_gate',{}).get('passed') is True and quality_check(r.get('TrainDev_eval_640',{}),runtime.get('quality_gate'))['passed'] and sha(r['checkpoint'])==r['checkpoint_sha256']:completed.append(jid);continue
                raise RuntimeError('Completed training receipt or checkpoint is corrupt')
            batch_limit=None
            for attempt in range(runtime['maximum_job_restarts']+1):
                prog_file=run/'models'/jid/'progress.json'
                if attempt>0 and prog_file.exists():
                    stale=read(prog_file)
                    stale.pop('physical_batch',None);stale.pop('error',None)
                    stale['status']='retrying_after_oom';stale['retry_attempt']=attempt;stale['batch_limit']=batch_limit
                    write_json(prog_file,stale)
                rc=worker(jid,batch_limit=batch_limit)
                if read(run/'CONTROL.json')['action']!='run':status(status='paused',current_job=jid);return 0
                if rc==0 and receipt.exists():completed.append(jid);break
                progress=read(prog_file) if prog_file.exists() else {}
                if rc==42:
                    batch=progress.get('physical_batch') or batch_limit or max(runtime.get('physical_batch_candidates',[1]))
                    if batch>1:batch_limit=max(1,batch//2);continue
                failed[jid]={'exit_code':rc,'progress':progress}
                if pilot:break
                status(status='failed',current_job=jid);return 1
            else:
                failed[jid]={'exit_code':rc,'reason':'retry_limit_exceeded'}
                status(status='retry_limit_exceeded',current_job=jid);return 1
        if pilot:
            status(status='evaluating_multiresolution_TrainDev',current_job=None)
            rows=_evaluate_pilot_multiresolution(run,execution)
            status(status='pilot_completed_with_failures' if failed else 'pilot_completed',current_job=None,
                   competitiveness_rows=len(rows),summary_csv=str(run/'PILOT_TRAINDEV_COMPETITIVENESS.csv'))
            return 0 if not failed else 1
        if runtime['auto_register_completed_bank'] and not failed and len(completed)==len(execution['job_order']):
            from .bank_rebuild import register_completed_bank
            register_completed_bank(run/'receipts')
        status(status='completed_and_registered' if runtime['auto_register_completed_bank'] else 'completed',current_job=None)
        return 0
    except BaseException as exc:
        import traceback
        traceback.print_exc();status(status='supervisor_failed',error=str(exc));return 1
    finally:
        lock.unlink(missing_ok=True)
