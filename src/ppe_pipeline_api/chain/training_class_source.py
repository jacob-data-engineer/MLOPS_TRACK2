"""Resolve and pin training classes without changing the source checkpoint."""
import copy


def resolve(detector, source, config, checkpoint):
    if source == 'model_name':
        return copy.deepcopy(detector)
    if source == 'dataset':
        recipe = (config.get('training_data_preparation') or {}).get('config') or config
        classes = (recipe.get('dataset_assemble') or {}).get('label_classes') or {}
    elif source == 'checkpoint':
        from ..data import pt_view
        classes = {str(row['id']): row['name'] for row in pt_view.inspect_registered(checkpoint)['classes']}
    else:
        raise ValueError('Choose a valid training class source.')
    if not classes or any(not str(k).isdigit() or not isinstance(v, str) or not v.strip() for k, v in classes.items()):
        raise ValueError('The selected class source has no valid classes.')
    names = [v.strip() for k, v in sorted(classes.items(), key=lambda item: int(item[0]))]
    if len(set(names)) != len(names):
        raise ValueError('The selected class source contains duplicate names.')
    return {**copy.deepcopy(detector), 'classes': {str(i): name for i, name in enumerate(names)}}
