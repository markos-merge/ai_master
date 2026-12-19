extends Button

const SeekPurseScene = preload( "res://SeekPursueScene.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = SeekPurseScene.instantiate()
