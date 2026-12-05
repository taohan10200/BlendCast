"""Select a Transformers model loader without dropping vision inputs."""


def vision_model_auto_class(model_path):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    try:
        from transformers import AutoModelForImageTextToText
        if type(config) in AutoModelForImageTextToText._model_mapping:
            return AutoModelForImageTextToText
    except ImportError:
        pass
    return AutoModelForCausalLM
