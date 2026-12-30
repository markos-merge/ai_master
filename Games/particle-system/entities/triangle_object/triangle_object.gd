extends CharacterBody2D
## Steering agent: turns behaviour nodes (SeekBehaviour, ...) into acceleration.

## Behaviour nodes are queried for `apply_force(self)` every physics frame.
var behaviours: Array = []

@export var mass: float = 1.0
@export var speed_limiter: float = -1.


func get_mass() -> float:
	return mass

func add_behaviour(behaviour: Node) -> void:
	if is_instance_valid(behaviour) and not behaviours.has(behaviour):
		behaviours.append(behaviour)


func _physics_process(delta: float) -> void:
	var force := Vector2.ZERO
	for behaviour in behaviours:
		if is_instance_valid(behaviour) and behaviour.has_method("apply_force"):
			force += behaviour.apply_force(self)


	move_and_slide()
	
	if mass > 0.0:
		velocity += force / mass * delta #velocity must be added later from theory
		if( speed_limiter > 0 ):
			velocity = min( speed_limiter, velocity.length() )*velocity.normalized()
	
	if velocity.length_squared() > 0.001:
		global_rotation = atan2(velocity.y, velocity.x )
