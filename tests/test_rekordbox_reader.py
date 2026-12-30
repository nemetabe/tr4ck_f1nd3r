from types import SimpleNamespace as Row

from tr4ck_f1nd3r.ingest.rekordbox_reader import (
    load_history,
    load_playlists,
    load_tracks,
)


def content(id_, path, deleted=0):
    return Row(ID=id_, Title="t", Artist=Row(Name="a"), Album=None, Genre=None,
               Label=None, BPM=13450, KeyName="8A", Rating=0, DJPlayCount=1,
               DateCreated="2026-01-01", Length=300, BitRate=320, BitDepth=16,
               FolderPath=path, FileSize=1, AnalysisDataPath="/x.DAT",
               rb_local_deleted=deleted)


def play(track_id, position, deleted=0):
    return Row(ContentID=track_id, TrackNo=position, created_at=None,
               rb_local_deleted=deleted)


def test_tracks_flag_missing_files_and_skip_deleted(tmp_path):
    real = tmp_path / "a.mp3"
    real.touch()
    db = Row(get_content=lambda: [
        content("1", str(real)), content("2", "/gone.mp3"),
        content("3", str(real), deleted=1), content("4", None)])

    df = load_tracks(db)

    assert df["id"].tolist() == [1, 2]
    assert df["file_exists"].tolist() == [True, False]


def test_playlists_skip_deleted_playlists_and_entries():
    song = Row(Content=Row(ID="1"), rb_local_deleted=0)
    removed = Row(Content=Row(ID="2"), rb_local_deleted=1)
    db = Row(get_playlist=lambda: [
        Row(ID="p", Name="keep", Songs=[song, removed], rb_local_deleted=0),
        Row(ID="q", Name="drop", Songs=[song], rb_local_deleted=1)])

    df = load_playlists(db)

    assert df["track_id"].tolist() == [1]
    assert df["playlist_id"].tolist() == ["p"]


def test_history_is_in_play_order():
    late = Row(ID="b", Name="late", DateCreated="2026-02-01", rb_local_deleted=0,
               Songs=[play("5", 1)])
    early = Row(ID="a", Name="early", DateCreated="2026-01-01", rb_local_deleted=0,
                Songs=[play("3", 2), play("9", 1), play("8", 3, deleted=1)])
    folder = Row(ID="c", Name="2026", DateCreated="2026-01-01",
                 rb_local_deleted=0, Songs=[])
    db = Row(get_history=lambda: [late, folder, early])

    assert load_history(db)["track_id"].tolist() == [9, 3, 5]
