import torch
from logging_config import logger


def get_device_info():
    """Get information about available devices and memory."""
    device_info = {
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
        "selected_device": "cpu"
    }

    if torch.cuda.is_available():
        try:
            device_properties = torch.cuda.get_device_properties(0)
            total_memory = device_properties.total_memory
            allocated_memory = torch.cuda.memory_allocated(0)
            free_memory = total_memory - allocated_memory

            device_info.update({
                "selected_device": "cuda" if free_memory > 2 * 1024 ** 3 else "cpu",
                "gpu_name": device_properties.name,
                "total_memory_gb": round(total_memory / 1024 ** 3, 2),
                "allocated_memory_gb": round(allocated_memory / 1024 ** 3, 2),
                "free_memory_gb": round(free_memory / 1024 ** 3, 2),
                "cuda_capability": f"{device_properties.major}.{device_properties.minor}"
            })
        except Exception as e:
            logger.warning(f"Error getting CUDA info: {str(e)}")
            device_info["selected_device"] = "cpu"

    elif device_info["mps_available"]:
        device_info["selected_device"] = "mps"

    return device_info


def optimize_training_parameters(data, device_info: dict, optimization_level: str):
    """Optimize training parameters based on system capabilities and user preferences."""

    # Start with user-provided parameters
    optimized_params = {
        "batch_size": data.batch_size,
        "max_length": data.max_length,
        "memory_optimization": optimization_level
    }

    # Apply optimization based on level and available memory
    if optimization_level == "auto":
        if device_info["selected_device"] == "cuda":
            free_memory_gb = device_info.get("free_memory_gb", 0)

            if free_memory_gb < 4:
                # Low memory - conservative settings
                optimized_params["batch_size"] = min(data.batch_size, 16)
                optimized_params["max_length"] = min(data.max_length, 256)
            elif free_memory_gb < 8:
                # Medium memory - moderate settings
                optimized_params["batch_size"] = min(data.batch_size, 32)
                optimized_params["max_length"] = min(data.max_length, 512)
            # High memory - use user settings or defaults

        else:
            # CPU - can handle larger batches but slower
            optimized_params["batch_size"] = min(max(data.batch_size, 32), 64)

    elif optimization_level == "conservative":
        optimized_params["batch_size"] = min(data.batch_size, 16)
        optimized_params["max_length"] = min(data.max_length, 256)

    elif optimization_level == "aggressive":
        if device_info["selected_device"] == "cuda":
            free_memory_gb = device_info.get("free_memory_gb", 0)
            if free_memory_gb > 8:
                optimized_params["batch_size"] = min(max(data.batch_size, 64), 128)
            else:
                optimized_params["batch_size"] = data.batch_size
        else:
            optimized_params["batch_size"] = min(max(data.batch_size, 64), 128)

    return optimized_params


def estimate_training_duration(optimized_params: dict, device_info: dict):
    """Estimate training duration based on parameters and device."""
    base_minutes = 5  # Base time for small dataset

    # Adjust based on a device
    if device_info["selected_device"] == "cuda":
        multiplier = 1.0
    elif device_info["selected_device"] == "mps":
        multiplier = 1.5
    else:  # CPU
        multiplier = 3.0

    # Adjust based on batch size (smaller batch = more iterations = longer time)
    batch_factor = 32 / optimized_params["batch_size"]

    estimated_minutes = base_minutes * multiplier * batch_factor
    return round(estimated_minutes, 1)