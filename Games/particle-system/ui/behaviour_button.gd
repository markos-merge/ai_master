extends Button

const SeekPurseScene = preload( "res://worlds/seek_pursue/seek_pursue_scene.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = SeekPurseScene.instantiate()
