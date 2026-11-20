import torch
from torch.utils.data import DataLoader
from .data import collate,move
from .backbones.registry import forward


def export(outputs,metas):
    foreground=outputs['pred_logits'].softmax(-1)[...,0]
    if 'pred_quality' in outputs:foreground=outputs['pred_quality'].squeeze(-1)
    if 'iou_scores' in outputs:foreground=foreground*outputs['iou_scores'].squeeze(-1).sigmoid()
    spans=outputs['pred_spans']
    logit=outputs.get('pred_exist_logits',outputs.get('pred_exist_logit')).reshape(-1)
    if not all(torch.isfinite(x).all() for x in (foreground,spans,logit)):
        raise FloatingPointError('Nonfinite prediction')
    result=[]
    for index,meta in enumerate(metas):
        boundaries=torch.stack((spans[index,:,0]-spans[index,:,1]/2,
                                spans[index,:,0]+spans[index,:,1]/2),-1)
        boundaries=boundaries.clamp(0,1)*meta['duration']
        scores=foreground[index]
        ordering=torch.argsort(scores,descending=True,stable=True)[:10]
        windows=[[round(float(boundaries[j,0]),4),round(float(boundaries[j,1]),4),float(scores[j])] for j in ordering]
        result.append(dict(qid=meta['qid'],vid=meta['vid'],pred_relevant_windows=windows,
                           pred_exist_score=float(logit[index].sigmoid())))
    return result


@torch.no_grad()
def predict(model,dataset,config,device):
    model.eval();rows=[]
    loader=DataLoader(dataset,batch_size=config['protocol']['eval_batch_size'],
        num_workers=config['protocol']['workers'],collate_fn=collate,shuffle=False)
    for metas,inputs,_ in loader:
        outputs=forward(model,config['backbone'],move(inputs,device),metas=metas)
        rows.extend(export_baseline(outputs, metas, config['backbone'], config['data']['clip_seconds'], config['architecture'].get('exist_gate_thd', 0.4)) if config.get('_method') == 'baseline' else export(outputs,metas))
    return rows


def export_baseline(outputs, metas, backbone, clip_length=2.0, threshold=0.4):
    """Historical standalone GMR baseline postprocessing for the first five models.

    BM-DETR, BAM-DETR and UVCOM use the shared SoccerGMR-GEQ exporter.
    """
    if backbone in ('bm_detr', 'bam_detr', 'uvcom'):
        return export(outputs, metas)
    scores = outputs['pred_logits'].softmax(-1)[..., 0]
    if backbone == 'sim_detr':
        scores = scores * outputs['iou_scores'].squeeze(-1).sigmoid()
    exist = outputs.get('pred_exist_logits', outputs.get('pred_exist_logit')).reshape(-1).sigmoid()
    spans = outputs['pred_spans']
    bounds = torch.stack((spans[...,0] - spans[...,1]/2, spans[...,0] + spans[...,1]/2), -1)
    results = []
    for index, meta in enumerate(metas):
        duration = float(meta['duration'])
        sample_scores = scores[index]
        if backbone == 'sim_detr' and exist[index] < threshold:
            sample_scores = sample_scores * exist[index]
        if backbone == 'sim_detr':
            windows=[]
            for span, score in zip(bounds[index].tolist(), sample_scores.tolist()):
                start=max(0.0,min(duration,round(float(span[0])*duration/clip_length)*clip_length))
                end=max(0.0,min(duration,round(float(span[1])*duration/clip_length)*clip_length))
                if end <= start:
                    if start < duration: end=min(duration,start+clip_length)
                    else: start,end=max(0.0,duration-clip_length),duration
                windows.append([start,end,float(score)])
            windows.sort(key=lambda x:x[2],reverse=True)
        else:
            times = torch.round(bounds[index].clamp(0,1)*duration/clip_length)*clip_length
            times = times.clamp(0,duration)
            windows = torch.cat((times,sample_scores[:,None]),-1).tolist()
            windows.sort(key=lambda x:x[2],reverse=True)
            if backbone=='eatr': windows=[[float(f'{v:.4f}') for v in w] for w in windows]
            elif backbone=='qd_detr': windows=[w[:2]+[round(w[2],4)] for w in windows]
        results.append({'qid':meta['qid'],'vid':meta['vid'],'pred_relevant_windows':windows,
                        'pred_exist_score':float(exist[index])})
    return results
