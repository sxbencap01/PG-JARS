"""Confirmed scene relations are applied before role splitting, never from AP."""
from pathlib import Path
from .io import ROOT, read, identity


def apply_confirmed_groups(data, dataset, relations=None):
    if relations is None:
        path = ROOT/'inputs/annotations/confirmed_near_duplicates.json'
        relations = read(path) if path.exists() else {'pairs': []}
    pairs = [p for p in relations.get('pairs', []) if p['dataset'] == dataset]
    if not pairs:
        return data
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    for im in data['images']:
        union('group:'+str(im['group_id']), 'file:'+Path(im['file_name']).name)
    for p in pairs:
        if not p.get('confirmed', False) or not p.get('evidence'):
            raise ValueError('Near-duplicate grouping requires explicit confirmation/evidence')
        union('file:'+p['left'], 'file:'+p['right'])
    components = {}
    for node in list(parent):
        components.setdefault(find(node), []).append(node)
    related = {find('file:'+p['left']) for p in pairs}
    for im in data['images']:
        root = find('file:'+Path(im['file_name']).name)
        if root in related:
            im.setdefault('original_group_id', im['group_id'])
            im['group_id'] = 'confirmed_scene:'+dataset+':'+identity(sorted(components[root]))[:20]
            im['group_unit'] = 'confirmed_near_duplicate_connected_component'
    return data
