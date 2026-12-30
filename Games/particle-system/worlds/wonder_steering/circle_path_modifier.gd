extends Node2D

@export var angle_change: float = 0.05
@export var ang_velocity: float = 0.6
@export var circle_cnt: Vector2 = Vector2( 400, 400 )
@export var rad: float = 100

var cur_theta: float = 0

func _physics_process(delta: float) -> void:
	#cur_theta += ang_velocity*delta
	#var tmp_theta := cur_theta + randf_range( -angle_change, angle_change )
	#self.global_position = circle_cnt + rad*Vector2( cos(tmp_theta), sin(tmp_theta) )
	cur_theta += randf_range( -angle_change, angle_change )
	self.global_position = circle_cnt + rad*Vector2( cos(cur_theta), sin(cur_theta) )
	
	
