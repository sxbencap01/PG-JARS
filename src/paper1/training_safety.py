"""Numerical stability, resource contracts and development-only quality gates."""
import math


class Float32LinearCoder:
    """Keep FCOS coordinate arithmetic out of low precision; preserve gradients."""
    def __init__(self, normalize_by_size=True):
        from torchvision.models.detection._utils import BoxLinearCoder
        self.delegate=BoxLinearCoder(normalize_by_size=normalize_by_size)

    def encode(self, boxes, targets):
        return self.delegate.encode(boxes.float(),targets.float())

    def decode(self, rel_codes, boxes):
        import torch
        with torch.autocast(device_type=rel_codes.device.type,enabled=False):
            return self.delegate.decode(rel_codes.float(),boxes.float())


def stabilize_detector(model, architecture):
    if architecture=='FCOS':
        model.box_coder=Float32LinearCoder()
        model.head.box_coder=Float32LinearCoder()
    return model


def configure_detection(model, architecture, settings):
    """Shared threshold/NMS/maxDet settings for development and final inference."""
    target=model.roi_heads if architecture=='FasterRCNN' else model
    target.score_thresh=float(settings.get('score_floor',.001))
    target.nms_thresh=float(settings.get('nms_iou',.5))
    target.detections_per_img=int(settings.get('max_det',100))
    return model


def job_runtime(runtime, job):
    result=dict(runtime);arch=job['architecture']
    result['precision']=runtime.get('precision_by_architecture',{}).get(arch,runtime['precision'])
    cap=runtime.get('physical_batch_cap_by_architecture',{}).get(arch)
    if cap:result['physical_batch_candidates']=[b for b in runtime['physical_batch_candidates'] if b<=cap]
    return result


def quality_check(evaluation, policy=None):
    policy=policy or {};reasons=[];ap=evaluation.get('mAP50_95')
    if ap is None or not math.isfinite(ap):reasons.append('nonfinite_fixed_panel_AP')
    elif ap<float(policy.get('minimum_mAP50_95',.1)):reasons.append('below_declared_development_AP_floor')
    if evaluation.get('predictions',0)<int(policy.get('minimum_predictions',1)):reasons.append('no_valid_detections')
    per_class=evaluation.get('per_class_AP',{})
    per_class_gt=evaluation.get('per_class_gt')
    unsupported=[]
    if policy.get('require_finite_per_class_AP',True):
        if not per_class:
            reasons.append('missing_fixed_class_support_or_nonfinite_AP')
        elif isinstance(per_class_gt,dict) and per_class_gt:
            bad_supported=[]
            for cid,gt_n in per_class_gt.items():
                if int(gt_n)<=0:
                    unsupported.append(str(cid))
                    continue
                val=per_class.get(cid,per_class.get(int(cid)) if str(cid).isdigit() else None)
                if val is None or not math.isfinite(val):
                    bad_supported.append(str(cid))
            if bad_supported:
                reasons.append('nonfinite_supported_class_AP')
            max_unsup=float(policy.get('maximum_unsupported_class_fraction',0.0))
            if unsupported and (len(unsupported)/len(per_class_gt))>max_unsup:
                reasons.append('missing_fixed_class_support_or_nonfinite_AP')
        elif any(v is None or not math.isfinite(v) for v in per_class.values()):
            reasons.append('missing_fixed_class_support_or_nonfinite_AP')
    return {'passed':not reasons,'reasons':reasons,'unsupported_classes':unsupported,'policy':policy,
            'scope':'TrainDev_only_technical_acceptance_not_SOTA_or_independent_generalization'}


def development_health(history, minimum_epoch=20, consecutive_checks=3):
    observed=[r for r in history if r.get('TrainDev_mAP50_95') is not None]
    recent=observed[-consecutive_checks:]
    failed=len(recent)==consecutive_checks and recent[-1]['epoch']>=minimum_epoch and all(
        r['TrainDev_mAP50_95']<=0 and r.get('predictions',0)==0 for r in recent)
    return {'passed':not failed,'reason':'persistent_zero_AP_and_no_detections' if failed else 'no_persistent_zero_output_failure',
            'minimum_epoch':minimum_epoch,'consecutive_checks':consecutive_checks}
