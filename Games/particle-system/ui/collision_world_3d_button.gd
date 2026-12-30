extends Button

const COLLISION_WORLD_3D = preload( "res://worlds/collision_3d/collision_world_3d.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = COLLISION_WORLD_3D.instantiate()
