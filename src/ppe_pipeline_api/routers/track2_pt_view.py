"""Authenticated, read-only checkpoint inspection."""
import io
import tarfile
from botocore.exceptions import ClientError
from fastapi import APIRouter, Depends, UploadFile, HTTPException
from pydantic import BaseModel
from ..auth import require_session
from ..data import pt_view
from ..training import track2_shared as t2

router = APIRouter()


def s3_read(action):
    try:
        return action()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ClientError as exc:
        code = exc.response.get('Error', {}).get('Code', '')
        if code in ('404', 'NoSuchKey', 'NoSuchBucket', 'NotFound'):
            raise HTTPException(404, 'The S3 bucket or checkpoint was not found.') from exc
        if code in ('403', 'AccessDenied'):
            raise HTTPException(403, 'The app does not have permission to read this S3 location.') from exc
        if code in ('412', 'PreconditionFailed'):
            raise HTTPException(409, 'The checkpoint changed while reading it. Please retry.') from exc
        raise HTTPException(502, 'Could not read S3. Please retry.') from exc


@router.get('/s3')
def list_s3(bucket: str, prefix: str = '', token: str = '', session=Depends(require_session)):
    return s3_read(lambda: pt_view.list_s3_checkpoints(bucket, prefix, token))


class S3Checkpoint(BaseModel):
    uri: str


@router.post('/s3')
def inspect_s3(payload: S3Checkpoint, session=Depends(require_session)):
    return s3_read(lambda: pt_view.inspect_s3(payload.uri.strip()))


@router.get('/registered')
def list_registered(session=Depends(require_session)):
    """List versions directly, without downloading metrics or model artifacts."""
    rows = []
    token = ''
    try:
        while True:
            kwargs = {'ModelPackageType': 'Versioned', 'MaxResults': 100,
                      'SortBy': 'CreationTime', 'SortOrder': 'Descending'}
            if token:
                kwargs['NextToken'] = token
            page = t2.sm.list_model_packages(**kwargs)
            for item in page.get('ModelPackageSummaryList', []):
                arn = item['ModelPackageArn']
                group, version = arn.rsplit('/', 2)[-2:]
                rows.append({'arn': arn, 'label': f'{group} · v{version}',
                             'status': item.get('ModelPackageStatus', '')})
            token = page.get('NextToken')
            if not token:
                return {'models': rows}
    except Exception as exc:
        raise HTTPException(502, f'Could not list registered models: {exc}') from exc


@router.post('/upload')
def upload(file: UploadFile, session=Depends(require_session)):
    try:
        return pt_view.inspect(file.file, file.filename or '')
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:
        file.file.close()


class Registered(BaseModel):
    arn: str


@router.post('/registered')
def registered(payload: Registered, session=Depends(require_session)):
    try:
        return pt_view.inspect_registered(payload.arn)
    except Exception as exc:
        raise HTTPException(422, f'Could not inspect registered model: {exc}') from exc
