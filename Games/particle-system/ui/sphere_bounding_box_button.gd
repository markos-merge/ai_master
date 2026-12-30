extends Button

const SPHERE_BOUNDING_BOX_SCENE = preload( "res://worlds/sphere_bounds/sphere_bounding_box_scene.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = SPHERE_BOUNDING_BOX_SCENE.instantiate()