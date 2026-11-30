import pytest
from ppe_pipeline_api.chain.training_class_source import resolve


def test_dataset_source_pins_all_classes_without_mutating_model():
    model = {'slug': 'example', 'classes': {'0': 'helmet'}}
    config = {'training_data_preparation': {'config': {'dataset_assemble': {
        'label_classes': {'2': 'person', '0': 'helmet', '1': 'gloves'}}}}}
    result = resolve(model, 'dataset', config, '')
    assert result['classes'] == {'0': 'helmet', '1': 'gloves', '2': 'person'}
    assert model['classes'] == {'0': 'helmet'}


def test_checkpoint_source_uses_actual_checkpoint_not_registry_names(monkeypatch):
    from ppe_pipeline_api.data import pt_view
    monkeypatch.setattr(pt_view, 'inspect_registered', lambda arn: {
        'classes': [{'id': 2, 'name': 'person'}, {'id': 0, 'name': 'helmet'}]})
    result = resolve({'classes': {'0': 'wrong'}}, 'checkpoint', {}, 'selected-arn')
    assert result['classes'] == {'0': 'helmet', '1': 'person'}


@pytest.mark.parametrize('classes', [{}, {'0': 'helmet', '1': 'helmet'}, {'bad': 'helmet'}])
def test_invalid_dataset_classes_are_rejected(classes):
    with pytest.raises(ValueError):
        resolve({}, 'dataset', {'dataset_assemble': {'label_classes': classes}}, '')


def test_legacy_source_keeps_saved_model_targets():
    model = {'classes': {'0': 'helmet'}}
    assert resolve(model, 'model_name', {}, '') == model
