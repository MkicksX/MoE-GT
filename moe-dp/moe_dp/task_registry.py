TASK_SPECS = {
    "Mug_Cleanup_T0": {
        "max_steps": 700,
        "interface": "MG_MugCleanup",
        "reset_key": "MugCleanup",
        "reset_objs": [
            {
                "reset_obj_name": "cleanup_object_joint0",
                "reset_trigger_step": 2,
                "reset_delay_steps": 4,
            }
        ],
    },
    "Coffee_Preparation_T0": {
        "max_steps": 1200,
        "interface": "MG_CoffeePreparation",
        "reset_key": "CoffeePreparation",
        "reset_objs": [
            {
                "reset_obj_name": "mug_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 2,
            }
        ],
    },
    "Hammer_Cleanup_T0": {
        "max_steps": 500,
        "interface": "MG_HammerCleanup",
        "reset_key": "HammerCleanup",
        "reset_objs": [
            {
                "reset_obj_name": "hammer_joint0",
                "reset_trigger_step": 2,
                "reset_delay_steps": 4,
            }
        ],
    },
    "Kitchen_T0": {
        "max_steps": 1200,
        "interface": "MG_Kitchen",
        "reset_key": "Kitchen",
        "reset_objs": [
            {
                "reset_obj_name": "PotObject_joint0",
                "reset_trigger_step": 2,
                "reset_delay_steps": 3,
            },
            {
                "reset_obj_name": "cube_bread_joint0",
                "reset_trigger_step": 4,
                "reset_delay_steps": 2,
            },
        ],
    },
    "Kitchen_Cleanup_T0": {
        "max_steps": 900,
        "interface": "MG_KitchenCleanup",
        "reset_key": "KitchenCleanupEnv",
        "reset_objs": [
            {
                "reset_obj_name": "cube_bread_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "Table_Cleanup_T0": {
        "max_steps": 1000,
        "interface": "MG_TableCleanup",
        "reset_key": "TableCleanup",
        "reset_objs": [
            {
                "reset_obj_name": "hammer_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "Square_D0": {
        "max_steps": 500,
        "interface": "MG_Square",
        "reset_key": "Square",
        "reset_objs": [
            {
                "reset_obj_name": "SquareNut_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "Stack_D0": {
        "max_steps": 500,
        "interface": "MG_Stack",
        "reset_key": "Stack",
        "reset_objs": [
            {
                "reset_obj_name": "cubeA_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "Threading_D0": {
        "max_steps": 700,
        "interface": "MG_Threading",
        "reset_key": "Threading",
        "reset_objs": [
            {
                "reset_obj_name": "needle_obj_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "StackThree_D0": {
        "max_steps": 700,
        "interface": "MG_StackThree",
        "reset_key": "StackThree",
        "reset_objs": [
            {
                "reset_obj_name": "cubeA_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "ThreePieceAssembly_D0": {
        "max_steps": 900,
        "interface": "MG_ThreePieceAssembly",
        "reset_key": "ThreePieceAssembly",
        "reset_objs": [
            {
                "reset_obj_name": "piece_1_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "NutAssembly_D0": {
        "max_steps": 900,
        "interface": "MG_NutAssembly",
        "reset_key": "NutAssembly",
        "reset_objs": [
            {
                "reset_obj_name": "SquareNut_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
    "PickPlace_D0": {
        "max_steps": 1000,
        "interface": "MG_PickPlace",
        "reset_key": "PickPlace",
        "reset_objs": [
            {
                "reset_obj_name": "Milk_joint0",
                "reset_trigger_step": 1,
                "reset_delay_steps": 4,
            }
        ],
    },
}

TASK_ALIASES = {
    "CoffeePreparation_D1": "Coffee_Preparation_T0",
    "KitchenCleanupEnv": "Kitchen_Cleanup_T0",
    "MugCleanup_D0": "Mug_Cleanup_T0",
    "TableCleanup_D0": "Table_Cleanup_T0",
}


def resolve_task_name(task_name: str) -> str:
    return TASK_ALIASES.get(task_name, task_name)


def get_task_spec(task_name: str):
    return TASK_SPECS[resolve_task_name(task_name)]


def get_max_steps(task_name: str) -> int:
    return get_task_spec(task_name)["max_steps"]


def get_interface_name(task_name: str) -> str:
    return get_task_spec(task_name)["interface"]


def get_reset_key(task_name: str):
    spec = TASK_SPECS.get(resolve_task_name(task_name))
    if spec is None:
        return None
    return spec.get("reset_key")


def get_reset_objs(task_name: str):
    spec = TASK_SPECS.get(resolve_task_name(task_name))
    if spec is None:
        return None
    return spec.get("reset_objs")
