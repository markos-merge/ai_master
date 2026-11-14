extends Node

var enable: bool = true;
var mul: float = 1.

func apply_force(obj) -> Vector3:
	if enable and obj.has_method("get_mass"):
		return -mul * World.gravity * obj.get_mass()
	return Vector3.ZERO
