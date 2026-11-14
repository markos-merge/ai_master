extends Node

var enable: bool = true;
var mul: float = 1.

func apply_force(obj) -> Vector2:
	if enable and obj.has_method("get_mass"):
		return mul * Vector2( World.gravity.x, World.gravity.y ) * obj.get_mass()
	return Vector2.ZERO
